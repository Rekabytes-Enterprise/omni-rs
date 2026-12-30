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
| `dn_step` with a sigmoid output gate | done |
| `hc_split`, `hc_mix`: gate and mean over 4 streams | done |
| `hc_combine`: weighted add into 4 streams | done |
| `rmsnorm_rows` per stream | done |
| `head_norm_rope`, `attn_gate`: norm, rotation and output gate of attention heads | done |
| `kv_store`, `attn_gqa_paged`: 8-bit KV cache in pages | done |
| `moe_gate_up`, `moe_down` with Q8_0 shared experts, `moe_sum` | done |
| `qsa_pool`: average, norm and rotate finished blocks | done |
| `gemm` with `relu4`, `qsa_pick`: score blocks, keep 512 | done |
| `attn_gqa_picked`: attention over a list of blocks, not a range | done |
| `gemm`: matrix products for many tokens at once, any weight type | done |
| `moe_act`, `moe_add`: experts for a whole group of tokens | done |
| `ple_gate`, `ple_conv`: n-gram gate and dilated convolution | done |

BF16 matrices are converted to Q8_0 when loading, to reuse `matmul_q8_0`. This changes the numbers slightly,
so phase 2 measured the error first (see its results).

## Phases

Each phase ends with a check, then a stop. The CPU reference from phase 2 is what later phases are checked against.

1. **Loader and config. Done 2026-12-23.** `omni inspect` and `omni plan` accept the Qwen4 file. Results below.
2. **CPU reference. Done 2026-12-23.** A slow, correct forward pass in `src/reference.rs`, with the n-gram table
   read from the SSD. It matches Qwen's code on a small random model. Results below.
3. **GPU kernels, dense attention. Done 2026-12-23.** `omni generate --gpu` runs the whole model, for texts of up to
   2,048 tokens. The code is in `src/cuda/qwen4.rs`. Results below.
4. **Sparse attention and long prompts. Done 2026-12-28.** Block selection, then reading prompts layer by layer. Check: picked
   blocks equal the CPU reference, layer-by-layer reading gives the same logits as small batches, then planted
   facts are found in prompts of 32K and 128K tokens. Results below.
5. **Speed. Partly done 2026-12-28:** the hot-expert list, and KV pages sharing VRAM with experts. The rest is open.
   Full list: expert cache on Qwen4, KV pages and experts sharing VRAM, checkpoints inside long prompts, kernel
   profiling, measured CPU/GPU split, MTP with cheaper drafting, then expert prediction.
6. **Server. Done 2026-12-28.** The Qwen4 chat template and tool-call format, then the systemd service. Results below.

The earlier 35B ran at 34 to 41 tokens/s here. Qwen4 has the same expert load plus hyper-connections. Phase 3 measured
35 to 42 tokens/s.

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
| 8,192 | 72 | 73 | 73 |
| 32,768 | 65 | 69 | 70 |
| 65,536 | 55 | 64 | 66 |
| 131,072 | 35 | 53 | 57 |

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
- Commands that can't run the model yet refuse it (`ModelConfig::ensure_runnable`).

`omni plan` with 8.2 GB of VRAM gives this many experts per layer in VRAM, out of 256:

| Context | 16-bit KV | 8-bit KV |
|---|---|---|
| 8,192 | 72 | 73 |
| 32,768 | 65 | 69 |
| 65,536 | 55 | 64 |
| 131,072 | 35 | 53 |
| 262,144 | doesn't fit | 32 |

At 32K with 8-bit KV, RAM use is planned at 14.1 GB. The plan sets aside 0.3 GB of VRAM for scratch buffers and CUDA,
and 0.3 GB of RAM for the program. Phase 3 measured 0.25 GB and 0.24 GB.

Found on the way:

- This file has no MTP block. ggml-org ships it separately (`mtp-Qwen4-35B-A3B-*.gguf`), so phase 5 must load
  a second model file.
- The hot-expert list and saved chats identify a model by the size of the opened file. For a split model that is
  only the first part, which doesn't identify it well. Fixed 2026-12-28: they use the total size of all parts.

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

## Phase 3 results

**The kernels are right.** `src/cuda/qwen4_tests.rs` compares every part with the CPU reference on a random model with
GPU-sized heads, in uneven chunks and across a KV page boundary. The differences are about 1e-6. The reference rounds
BF16 matrices and cached values as the GPU does. `omni reference MODEL --file TEXT --compare-gpu` does the same on the
real weights, running each layer from the reference's own input:

| Real weights | Error of one layer, relative to what it adds |
|---|---|
| 9 tokens, all their experts in VRAM | 0.0001% in most layers, 0.004% at worst |
| 1,989 tokens, about half of the expert lookups on the CPU | 0.02 to 0.6% |

The second row is the CPU's expert kernel, which rounds its inputs to 8 bits. It was like that before Qwen4.

As a whole, over those 1,989 tokens the GPU and the reference have the same first choice for 1,873 tokens (94%), with a
mean KL divergence of 0.017. Perplexity is 6.175 against 6.167, so predictions are as good.

**Speed** (8.2 GB of VRAM, 74 of 256 experts per layer, 5 threads, no list of hot experts loaded at start):

| Test | Tokens/s |
|---|---|
| Writing a 300-token answer | 35 and 37 (two runs) |
| Writing 40 tokens after a 1,989-token prompt | 42 |
| Reading that prompt, 32 tokens at once | 89 |
| Reading it 128 at once, with 69 experts per layer | 63 |
| Reading it 512 at once, with 69 experts per layer | 44 |

- Larger batches read slower because the expert cache takes in only 4 experts per pass, so fewer passes leave more work
  to the CPU. Phase 4 loads each expert a group needs once per group instead.
- Experts take over half of the time in both cases. Hyper-connections and DeltaNet come next, about 5 ms per
  token each when writing. Those times are too high in absolute terms, because measuring waits for the GPU after each part.
- Starting takes 1.4 s.

**Memory.** At most 8.10 of 8.22 GB of VRAM and 14.8 GB of RAM were in use, both with 512 tokens at once. Scoring
every token in the comparison took 8.17 GB, which is close to the limit.

**N-gram table.** A 1,989-token prompt used 32,000 rows, and 25,000 of them came from the disk. The model waited 0.06 s
for them in total, because reading starts before layer 0 runs. Part of the table may already have been in the system's
file cache, so a cold start can be slower.

Not covered in this phase: chat, the server and the hot-expert list (added in phases 5 and 6), and drafting.
The older models share changed kernels (`dn_conv`, `dn_step`, `rmsnorm_rows`, the attention body and the expert kernels).
Their variant of `dn_step` has its own test, but no older model is left on this machine for a full run.

## Phase 4 results

The first 128K run, on 2026-12-24, stopped after about 94,000 tokens because the graphics card dropped off the PCIe bus
(Xid 79). The cause isn't known. The checks were finished on 2026-12-28 with the card limited to 140 W and 1,600 MHz,
and it stayed on the bus. Those limits reset at every restart of the machine.

**The real weights match the reference past 2,048 tokens.** On a 3,385-token text, `omni reference --compare-gpu` gives
the same first choice for 3,319 tokens (98%), with a mean KL divergence of 0.0038. Perplexity is 3.151 against 3.149.
A single layer is off by at most 0.23% of what it adds.

**What works on the random test model.** The blocks the GPU picks are exactly the reference's, also with many equal
scores. Experts run for a group of up to 2,048 tokens differ from the reference by about 1e-5, whether they are in
VRAM or not. Over 4,300 tokens, 6 tokens differ by more than 0.1% when read in groups and 5 when read 33 at a time,
at most by 2.3%. The likely cause is two blocks that score almost the same, where rounding decides which one gets in.

**Planted facts.** `~/.cache/omni-ref/long/make.py` builds a prompt from the READMEs of Rust crates, hides five facts at
3, 27, 50, 76 and 96% of the text, and asks for all five at the end.

| Prompt | Facts found | Reading, tokens/s |
|---|---|---|
| 7,689 tokens | 5 of 5 | 442 |
| 30,365 tokens | 5 of 5 | 468 |
| 130,370 tokens | 5 of 5 | 434 |

The first two runs are from 2026-12-24, the last from 2026-12-28 with the limits above. They had the model's files in
RAM already, 8.2 GB of VRAM and 4 threads. The first 8K run after a pause read
at 211 tokens/s, with groups of 2,048, because it had to wait for the disk.

**How a prompt is read.** Groups of 4,096 tokens go through one layer at a time. Experts that aren't in VRAM pass
through a small ring there, 8 at a time, and each is copied once per group. Inputs of fewer than 64 tokens still use
the CPU for missing experts. That limit is an estimate, not a measurement.

**Time per prompt token** in the 30K run: experts 0.95 ms, DeltaNet 0.46, hyper-connections 0.39, attention 0.31.

**Memory.** At most 8.07 of 8.22 GB of VRAM and 13.9 GB of RAM in the 30K run, and 8.14 GB and 16.0 GB in the 128K run.

**Writing** ran at 24 to 29 tokens/s after the shorter prompts and 20 after 128K. That is not a loss from the new code:
a 300-token answer to a short question ran at 36 tokens/s in two runs on 2026-12-28, as in phase 3.

## Phase 5 results so far

**KV pages share VRAM with experts.** A chat takes room from the expert cache as it grows and gives it back when it
ends. With a limit of 131,072 tokens, an empty chat now has 72 experts per layer in VRAM, where reserving the whole KV
cache left 51.

**Hot-expert list.** The experts used most are saved when the program stops and loaded at the next start, in about 1 s.

**Matrix kernels** use the card's 16-bit tensor cores for groups of tokens, and split rows over their columns for up to
8 tokens. A pass for one token went from 31.1 to 28.8 ms, for four from 62.6 to 51.3.

**Guessing ahead** (`--mtp`). The MTP block from its own file guesses up to 2 more tokens, and one pass checks them. On
700 tokens of a README text, passes of 3 tokens chose the same token as group reading 683 times, passes of 1 token 685
times. The rest is the CPU's 8-bit rounding.

**How many to guess** (`src/pace.rs`). Each pass measures what its guesses cost: about 3 ms to make one and 7 to 8 ms to
check it, on top of 21 to 28 ms for the pass. A guess is made only when the tokens it is likely to add are worth more
than that time, and the likelihood is learned from how often guesses of the same confidence were right. Over five
prompts in one chat, run twice, this wrote 49.9 tokens/s on average, where the fixed rule wrote 48.0. A limit of 3 guesses was no faster
than 2.

**Sharing missed experts** (`--stream-gb 8`, `src/cuda/split.rs`). Experts that often miss VRAM stay pinned in RAM, where
the model file is mapped, so the card copies them without the CPU. Of each layer's missed experts, the card takes as
many as let both finish together, by the measured cost of each. At 7.6 GB/s a copy takes 0.234 ms, and the CPU needs
about 0.146 ms per expert and token. Pinning takes 0.45 ms per expert, so it happens at the start, from the hot-expert
list, and rarely later. Pinned RAM also takes about 1% of its size in VRAM.

**Which experts stay in VRAM.** Replaying a trace of 951 tokens showed that the old rule missed 88 lookups per token and
a perfect one would miss 23. Qwen4 now uses counts that decay by 2% per token.

Three prompts in one chat (code, an explanation, a story; 300 tokens each at most) with `omni chat`, in tokens/s:

| Setting | Code | Explanation | Story |
|---|---|---|---|
| Plain, old cache rule | 33 to 37 | 36 to 38 | 42 |
| Plain, new rule | 36 | 41 | 45 |
| Guessing 2, old rule | 35 | 40 | 41 |
| Guessing 2 and sharing, old rule | 41 | 46 | 45 |
| Guessing 2, sharing, new rule | 51 | 50 to 53 | 47 to 50 |

Runs differ by about 5%. Through the server: code 59, an explanation 49, a short Malay answer 39, and 46 after a prompt
of 30,402 tokens, which it read at 569 tokens/s.

**Save points inside prompts** (2026-12-29). A save point holds everything but the KV pages, which only grow: 66 MB,
copied in 28 ms. Time to the first word through the server, in seconds:

| Request after a long text was read | 7,700 tokens | 30,400 tokens |
|---|---|---|
| Whole text read (before, for all but the follow-up) | 8.7 | 34.7 |
| Another question about the same text | 4.2 | 3.2 |
| The same prompt again | 0.15 | 0.31 |
| Follow-up with its message edited | 1.1 | 1.3 |
| Follow-up after an answer was stopped | 1.1 | 1.2 |

On the real model, scores after going back differ from the first reading by as much as those of a second full reading do:
59 of 61 next tokens agree either way.

The kernel that picks experts left jobs unwritten when a score was NaN, and the next kernel then read from a stray
address. NaN now ranks last, so the pass ends in an error as intended.

**Expert prediction: tested, not built** (2026-12-29). On a recording of 1,521 tokens, a layer's own router run one layer early
named 57% of the missed experts in its first 8 guesses. Simulated with a fast link, fetching those would gain 0 to 3%,
and perfect guesses 2 to 5%: a missed expert can be copied at the moment it's needed.

PCIe copies ran at 7.6 GB/s on 2026-12-28, because the card's IOMMU group was back on `DMA-FQ`. With `identity` they run at
25.3 GB/s (2026-12-29). That took writing from 52 to 55 tokens/s, and reading 30,400 tokens from 889 to 1,190. `iommu=pt` is
in the boot settings now. The measurements in this section are from before, unless they say otherwise.

**Faster reading** (2026-12-29). The parts that run when a group of tokens is read got new kernels:

- *Matrix products* (`gemm16`) round each weight and each input to 11 bits once. The version before kept the rest of
  every value in a second product. There is one kernel per weight type, so two blocks fit on a core, and rows are spread
  over the shared memory banks. `output.weight` with 512 tokens takes 24 ms. The products alone take 17.7 ms.
- *DeltaNet step*: the state of a head stays in registers for the whole batch. 1.48 s became 0.79 s on 7,820 tokens.
- *Attention* runs on the tensor cores and converts each cached value once instead of once per query head. 1.50 s became 0.23 s.
- *Expert choice* uses all four CPU threads, and pinned experts go to the card without a copy in RAM.

| Text | Before, tokens/s | Now, tokens/s |
|---|---|---|
| 7,820 tokens, `omni generate`, empty expert cache | 545 | 802 to 825 |
| 30,402 tokens, running as the service | 569 | 889 |

All five planted facts were found at 7.5K and 30K tokens. Writing stayed at 49 to 55 tokens/s.

What the rounding costs, against the exact reference:

| Text | Same first choice, before | Now | Perplexity: exact | Before | Now |
|---|---|---|---|---|---|
| Prose, 943 tokens | 937 | 925 | 3.1186 | 3.1286 | 3.1055 |
| Rust code, 1,135 tokens | 1,123 | 1,100 | 2.8993 | 2.9060 | 2.9012 |
| Mixed, 976 tokens | 955 | 947 | 3.4604 | 3.4690 | 3.4480 |

So the predictions are as good, but the engine follows the exact model less closely. Fewer than 9 tokens at once, as when
writing, still use the exact products.

Of the 9.5 s that are left, copying experts over the slow link takes about half. Groups of 8,192 tokens would halve that,
but don't fit without 2 or 3 fewer cached experts per layer.

**The card picks experts itself** (2026-12-29, up to 63 tokens at once). `moe_route` chooses each token's experts, looks
up which are in VRAM and writes the jobs, so those start without the CPU. The CPU gets the picks and inputs on a stream of
its own and only sees to the missing experts. Loading an expert for one layer no longer holds up the others.

Five prompts in one chat, two runs each, alternating: 51.8 and 52.1 tokens/s, where the version before wrote 50.4 both
times. In 27 s of writing the CPU computes missing experts for 9 s, and the CPU waits for the card's picks for 7 s. Queueing whole
passes ahead was not built: four of five layers miss at least one expert, so the card has to wait for the CPU there anyway.

## Phase 6 results

`omni serve` and `omni chat` run Qwen4. The rendered prompts equal the output of Qwen's own template on 28 test chats
(`tools/render_qwen4_template.py`, `tests/data/qwen4_chats.json`), with tools, tool results and thinking levels.

Checked through the server, at a limit of 131,072 tokens:

| Check | Result |
|---|---|
| 8 coding tasks in `eval/tasks`, no thinking | 8 of 8 pass their tests, 29 to 35 tokens/s |
| The same with thinking | 7 of 8; one program rejected valid Roman numerals |
| Tool call, and an answer that uses its result | correct |
| Planted facts in 130,381 tokens, running as the systemd service | 5 of 5, read at 457 tokens/s, written at 22 |
| Back to that chat after another one | 130,437 tokens reused, answer in 1.3 s |
| A 30K-token chat after a server restart | 30,465 tokens reused, answer in 0.5 s |

The process used at most 17.7 GB of RAM, and the card reached 74 C and 116 W.

Known limits: images aren't supported (added on 2026-12-30, below).

**Choosing words** (2026-12-29). `temperature` works, capped at 0.7 and drawing from the likeliest 95%. Without the cut-off,
about 1,800 words at 0.7 had one slip into another script. At 1 there were many, and a few even with the cut-off.

Doubled words, noted here on 2026-12-28, didn't turn up again in 2,700 new words. Of 7,277 tokens written with guesses, a second
reading disagreed clearly (by more than 1.0) on 24. Replaying 1,889 tokens without guesses gave as many such cases, so
they come from rounding at close calls, not from guessing ahead.

**Checked again after phase 5** (2026-12-29, through the service, fast link):

| Check | Result | On 2026-12-28 |
|---|---|---|
| 8 coding tasks, no thinking | 7 of 8 | 8 of 8 |
| The same with thinking | 8 of 8 | 7 of 8 |
| Planted facts in 130,381 tokens | 5 of 5, read at 1,124 tokens/s, written at 43 | 5 of 5, 457 and 22 |
| Back to that chat after another one | 130,437 tokens reused, answer in 0.7 s | 1.3 s |

The task that failed is `calc`: the program reads a number and doesn't move past it. Asked 14 times each, this version got it
right 13 times and the one from before the faster reading 12 times, with the same mistake. So it's the model's.

**Pictures** (2026-12-30). The vision part (`src/cuda/qwen4_eyes.rs`) has 27 layers and runs on the card, with its weights copied there
one layer at a time. Checked against Qwen's own code on four pictures:

| Picture | Tokens | Time | VRAM | Off by |
|---|---|---|---|---|
| Full HD, 1920 x 1080 | 2,040 | 4.1 s | 239 MB | 0.17% |
| Smaller screenshot | 475 | 0.35 s | 92 MB | 0.17% |
| JPEG | 160 | 0.2 s | 63 MB | 0.15% |
| Icon | 80 | 0.17 s | 46 MB | 0.14% |

With all 16 heads at once the full HD one took 3 s and 281 MB. The card has 305 MB free, so 8 heads run at a time.

In the text model a picture's tokens have a time, a row and a column as positions, and the text goes on after the largest of
them. A test compares this with the CPU reference: with the right positions half of the rows after a picture are within 0.4%,
and with plain ones they are off by 5%.
