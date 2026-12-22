# Qwen4-35B-A3B on rkb: what to build

Written 2026-12-23. Sources: the Hugging Face config of `Qwen/Qwen4-35B-A3B`, the GGUF headers of
`ggml-org/Qwen4-35B-A3B-GGUF` (Q4_K_M), and Qwen's published model code in Hugging Face transformers, commit
`22a44c7`, file `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`. Where this plan and that code
disagree, the code is right.

Target machine: RTX 3060 Ti (8 GB), i7-11700, 32 GB RAM, NVMe disk. Omni may use 8.2 GB of VRAM and 18 GB of RAM.

Target context: 128K tokens (131,072). See "Design for 128K context".

## Model file

Use `ggml-org/Qwen4-35B-A3B-GGUF`, Q4_K_M: three parts, 32.9 GB. Omni already has kernels for its expert
format, Q4_K. The unsloth UD-Q4_K_M file also needs IQ4_XS and Q5_K kernels, so it comes later if at all.

| Part of the model | Format | Size | Where it goes |
|---|---|---|---|
| Experts, 40 layers x 256 (1.77 MB each) | Q4_K | 18.1 GB | VRAM cache, the rest in RAM |
| N-gram table, 160,003,584 rows x 128 | IQ4_NL | 11.5 GB | NVMe, 16 rows (1.2 KB) read per token |
| Hyper-connection matrices | Q8_0 and BF16 | about 0.52 GB, or 0.36 GB with all in Q8_0 | VRAM |
| Attention, DeltaNet, shared experts, head | Q8_0 | see header | VRAM |

## Same as the 35B MoE that Omni already runs (`qwen35moe`)

- 40 layers, hidden size 2048, every 4th layer is attention, the others DeltaNet.
- 256 experts, 8 per token, expert width 512, plus one gated shared expert.
- Attention: 16 query heads, 2 KV heads, head size 256, RoPE on 64 dimensions.
- The expert cache, expert streaming, async loads and CPU expert kernels need no change in principle.

## Different, so it needs new code

1. **Loader.** Architecture name `qwen4exp`, a file split in 3 parts, and new types IQ4_NL (n-gram table)
   and BF16 products. Several matrices are merged: `attn_qkv_gate` holds qkv then z, `ssm_beta_alpha` holds
   beta then alpha, `hc_*_down_inject` holds 256 down rows then 4 inject rows.
2. **Hyper-connections.** They replace the two layer norms of each layer. The residual is 4 streams of 2048,
   and all 4 start as copies of the embedding.
   - Mix, before each block: RMS-norm each stream, multiply by its weight, flatten to 8192, multiply by
     `down_inject`, scale by 1/4. The first 256 values go through SiLU and `up` to give a gate of 8192.
     Block input = mean over the 4 streams of (normed value x sigmoid(gate)).
   - Combine, after each block: stream s += block output x 2 x sigmoid(inject[s]).
   - The output head uses the same mix without inject. There is no other output norm.
3. **DeltaNet output gate.** Sigmoid, where `dn_step` now applies SiLU. The rest of the recurrence matches.
4. **Sparse attention (QSA).** Each attention layer picks which cached tokens to read.
   - Indexer keys (128 values per token) are averaged over blocks of 4 tokens, then normed, then rotated to
     the position of the block's first token.
   - Score of a block = sum over 4 indexer query heads of max(0, q . k) / sqrt(128).
   - The layer attends to the best 512 blocks (2,048 tokens) plus the unfinished block of up to 3 tokens.
   - Up to 2,048 tokens of context this selects everything, so it equals the dense attention Omni has.
   - The attention output is multiplied per head by a sigmoid gate, packed next to the query in `attn_q`.
5. **N-gram embedding**, at layer index 1 only. Hash the last 2 and last 3 tokens (8 hashes each) to 16 table
   rows, join them into 2048 values, then key, value, gate and a depthwise convolution (kernel 4, dilation 3).
   An EOS token (248044) resets the window. The table lookup runs on the CPU.
6. **MTP block.** Its input is the 4-stream residual, and it has its own hyper-connections and indexer.

## GPU kernels

| Kernel | Status |
|---|---|
| `matmul_q4k`, `matmul_q8_0`, `matmul_f32`, `moe_gate_up`, `moe_down`, `dn_conv` | exist, reuse |
| `dn_step` with a sigmoid output gate | small change |
| `hc_mix`: gate and mean over 4 streams | new |
| `hc_combine`: weighted add into 4 streams | new |
| `rmsnorm_rows` per stream | exists, call with 4 rows per token |
| `qsa_pool`: average, norm and rotate finished blocks | new |
| `qsa_score` and `qsa_topk`: score blocks, keep 512 | new |
| `attn_gqa_*` reading a list of cells, not a range | new variant |
| `ple_gate_conv`: n-gram gate and dilated convolution | new |

BF16 matrices are converted to Q8_0 when loading, to reuse `matmul_q8_0`. This changes the numbers slightly,
so phase 2 measured the error first (see its results).

## Phases

Each phase ends with a check, then a stop. The CPU reference from phase 2 is what later phases are checked against.

1. **Loader and config. Done 2026-12-23.** `omni inspect` and `omni plan` accept the Qwen4 file. Results below.
2. **CPU reference. Done 2026-12-23.** A slow, correct forward pass in `src/reference.rs`, with the n-gram table
   read from the SSD. It matches Qwen's code on a small random model. Results below.
3. **GPU kernels, dense attention.** Hyper-connections, DeltaNet gate, n-gram layer with its row cache, 8-bit KV
   cache in pages.
   Check: each kernel against the CPU reference, then the full pass, with contexts up to 2,048 tokens.
4. **Sparse attention and long prompts.** Block selection, then reading prompts layer by layer. Check: picked
   blocks equal the CPU reference, layer-by-layer reading gives the same logits as small batches, then planted
   facts are found in prompts of 32K and 128K tokens.
5. **Speed.** Expert cache on Qwen4, KV pages and experts sharing VRAM, checkpoints inside long prompts, kernel
   profiling, measured CPU/GPU split, MTP with cheaper drafting, then expert prediction.
6. **Server.** The Qwen4 chat template and tool-call format, then the systemd service.

Speed is not known yet. The earlier 35B ran at 34 to 41 tokens/s here. Qwen4 has the same expert load plus
hyper-connections, which also take VRAM from the expert cache (about 5 to 7 fewer experts per layer).

## Design for 128K context

Based on Magnitude (github.com/magnitudedev/magnitude, commit `01ed5c0`), a Rust engine that has a `qwen4exp`
family and streams experts. Its source was read, not run. It is Apache 2.0: code copied from it must keep its
license notices.

**What makes 128K hard**

- *Reading the prompt.* The old engine read a 13,301-token prompt at 51 tokens/s. At that speed 128K tokens take
  43 minutes. At 300 tokens/s they take 7.
- *VRAM.* The KV cache takes space from cached experts. Attention itself is not the problem: each layer reads
  about 2,048 selected tokens whatever the context length.

**Decisions**

1. **8-bit KV cache by default.** At 128K it takes 1.5 GB with the block index, against 2.8 GB in 16 bits.
2. **KV memory in pages.** The cache takes a page of VRAM when it needs one, not all of 128K at the start.
   Attention kernels must therefore accept a list of pages, not one continuous range. Cached experts give up
   VRAM as the chat grows and get it back when the chat ends.
3. **Prompts are read layer by layer.** A group of thousands of tokens passes through one layer before the next.
   Each expert the group needs is then loaded once per group. Two consequences for the kernels:
   - Hidden states of the whole group stay in memory between layers: 4 streams x 2,048 values x 4 bytes = 32 KB
     per token, so 134 MB for 4,096 tokens.
   - DeltaNet state and the n-gram convolution carry over from one part of the group to the next.
4. **Checkpoints inside long prompts.** 30 of 40 layers keep a running state that can't be rewound, so a prompt
   can only be resumed where that state was saved. One checkpoint is about 66 MB of running state, so they go in
   RAM, spaced at least 2,048 tokens apart, with a limit on their number.

**Expected memory** (8.2 GB of VRAM; experts per layer in VRAM, out of 256)

| Context in use | 16-bit KV | 8-bit KV | 8-bit keys, 4-bit values |
|---|---|---|---|
| 8,192 | 69 | 70 | 70 |
| 32,768 | 62 | 66 | 67 |
| 65,536 | 52 | 61 | 63 |
| 131,072 | 33 | 50 | 54 |

With decision 2 these depend on the context in use, not on the limit. The first two columns come from `omni plan`,
the last is estimated from Magnitude's format (32-value groups, each with a 16-bit scale and offset).

**To test later, not decided**

- *4-bit values.* About 4 more experts per layer at 128K. No published quality results were found in Magnitude's
  repository, so compare answers on long prompts first.
- *KV cache in RAM.* Keep only the block index in VRAM (84 MB at 128K) and copy the selected tokens over PCIe:
  about 22 MB per token in 8 bits, or 0.9 ms at 25 GB/s. That would leave about 70 experts in VRAM at any length.
  Reading prompts this way may be slow, because every prompt token selects its own blocks.

## Other ideas from Magnitude

Found by comparing the two codebases on 2026-12-23. Omni takes the ideas and writes its own code: Magnitude's
kernels depend on its own compiler. Speeds below were measured with the older older 35B, not Qwen4.

1. **N-gram table on the SSD (phases 2 and 3).** The table is 11.5 GB and doesn't fit in the RAM budget beside the
   experts. Each token needs 16 rows of 72 bytes.
   - Phase 2 reads rows straight from the file.
   - Phase 3 keeps recently used rows in RAM, and reads a prompt group's rows before the group reaches layer 1.
   - Check: values equal a direct read of the file. Measure the time spent waiting for rows on a long prompt.
2. **Measured CPU/GPU split (phase 5).** An expert missing from VRAM can be computed by the CPU, or copied to the
   GPU and computed there. `--stream-gb` already chooses between them with fixed costs. Measure the costs at start
   instead, then pick the split where the slower side finishes first.
   - CPU experts took 12.5 ms of about 29 ms per token. The fixed-cost version gained 3 to 6%, so expect little.
   - Check: faster than fixed costs on both 500-token test prompts, by more than the usual spread of 2 tokens/s.
3. **Cheaper drafting (phase 5).** The chain of MTP guesses stays on the GPU, with no trip to the CPU between
   guesses. While reading a prompt, the MTP block only writes the state it needs later and computes no guesses.
   - Limit: checking 2 tokens needs about twice the missing experts, and this doesn't change that.
   - Check: output equals plain decoding with the expert cache frozen, and prompts read as fast as without MTP.
4. **Expert prediction (phase 5, last).** Rank experts by expected use, from routing history and from the experts
   that guessed tokens would need, and load them early.
   - The current policy hits 67 to 72% at 70 experts per layer. The best possible is 88 to 89%.
   - Test it in `omni cache-sim` first, then for real. A policy that won in the simulator before ran 1 to 2
     tokens/s slower, so only the real run decides.

Not taken: automatic kernel tuning and other GPU makers (Omni targets one card), and parallel requests (for now).

## Phase 1 results

Checked on the real headers of the ggml-org Q4_K_M file, without downloading the weights:

- 25 settings match Qwen's official config, and all 882 tensors have the expected shapes.
- The three parts open as one model. A missing, truncated, renamed or mismatched part gives an error.
- Only `omni reference` runs the model; the other commands refuse it until phase 3 (`ModelConfig::ensure_runnable`).

`omni plan` with 8.2 GB of VRAM gives this many experts per layer in VRAM, out of 256:

| Context | 16-bit KV | 8-bit KV |
|---|---|---|
| 8,192 | 69 | 70 |
| 32,768 | 62 | 66 |
| 65,536 | 52 | 61 |
| 131,072 | 33 | 50 |
| 262,144 | doesn't fit | 29 |

At 32K with 16-bit KV, RAM use is planned at 15.3 GB. Two numbers in the plan are guesses: 0.5 GB of VRAM for
scratch buffers and 1 GB of RAM for the program. Phase 3 replaces them with measurements.

Found on the way:

- This file has no MTP block. ggml-org ships it separately (`mtp-Qwen4-35B-A3B-*.gguf`), so phase 5 must load
  a second model file.
- The hot-expert list and saved chats identify a model by the size of the opened file. For a split model that is
  only the first part, which doesn't identify it well. Fix this before phase 5 uses them.

## Phase 2 results

`omni reference MODEL "text"` runs the whole model on the CPU. It expands weights to f32 and rounds nothing else.

**The maths matches Qwen's code.** `tools/make_tiny_qwen4.py` runs that code on a small random model with every kind
of layer. `tests/qwen4_reference.rs` compares Omni with it: the worst error after any layer is about 1e-5 of the
values' size, whether the 61 tokens arrive at once or in chunks of 1, 2, 7 or 40. Nine deliberate mistakes, such as
skipping block selection or using the wrong gate, each made the test fail.

**The real file holds Qwen's weights in the layout Omni expects.** 65 comparisons with the published weights cover all
matrices of a DeltaNet layer and an attention layer (3 of their 256 experts), and the n-gram layer, embeddings and
output head (parts of the large tables). Unrounded tensors are equal. Rounded ones differ by 0.5 to 0.8% (Q8_0) and
about 7.5% (4-bit), which is their rounding error.

**The full model gives sensible answers:**

| Input | Result |
|---|---|
| "The capital of France is" | " Paris" first, 23% |
| "What is 17 times 23?" | 391 |
| A Rust function that reverses a string | correct code |
| 401 tokens of the GPL | predicts 399 of 400 tokens |
| 923 tokens of this project's README | predicts 60%, perplexity 5.5 |
| 3,060 tokens with a door code near the start | finds it, so sparse attention works past 2,048 tokens |

It reads prompts at about 6 tokens/s with 5 threads.

**Storing BF16 matrices as Q8_0** changes the most likely token at 29 of 400 README positions, with a mean KL divergence
of 0.015. Perplexity went from 6.45 to 6.35, so predictions got no worse on this one text. Phase 3 can use Q8_0, and
should compare its kernels with a reference that rounds the same way.

Not covered: images, the MTP block, and contexts over 3,060 tokens. Qwen's code leaves ties between block scores open;
Omni takes the earlier block.
