# Omni

A Rust inference engine for local LLMs, with its own CUDA kernels. It targets **Qwen4-35B-A3B** on an RTX 3060 Ti (8 GB) with 32 GB of RAM.

**Status:** Qwen4 (`qwen4exp`) runs on the GPU in `omni generate`, `omni chat` and `omni serve`, with up to 131,072 tokens of context. The server section below has the command. `omni reference` runs the model on the CPU, which is slow and meant for checking. The plan and all measurements are in [docs/qwen4-plan.md](docs/qwen4-plan.md). The engine also runs the older `qwen35` and `qwen35moe` architectures.

Omni began as a copy of `earlier-engine` on 2026-12-23. Unless they name Qwen4, the measurements below come from that engine, with the older models, which are no longer on rkb.

This project is separate from Omni System One (`~/github/omni`), which is a decision model.

## Older-9B

An inference engine in Rust for **Older-9B**, for an RTX 3060 Ti (8 GB) with 32 GB of RAM. It runs the Q8_0 file with about 6 GB of weights on the GPU and the rest on the CPU.

Status: **it generates correct text.**

| Mode | Layers that don't fit in VRAM | Speed | CPU use while generating |
|---|---|---|---|
| CPU only, old f32 code | n/a | 1.34 tokens/s | all 16 threads |
| `--gpu --offload stream` | layers 22–31 streamed from pinned RAM | 3.22 tokens/s | ~1 thread |
| `--gpu --threads 2 --cpus 7,15` | layers 24–31 on 2 threads (1 core), VNNI | 7.0 tokens/s | ~1.6 threads |
| **`--gpu --threads 4 --cpus 6,7,14,15`** (recommended) | layers 24–31 on 4 threads (2 cores), VNNI | **9.6 tokens/s** | **~2.4 threads** |

Prompts are processed in batches (`--batch`, default 32):
- **How it works:** each weight matrix is read once for the whole batch.
  - On the GPU, a kernel computes 4 rows × 16 tokens per warp.
  - On the CPU, the VNNI kernel decodes each weight block once and applies it to 8 tokens.
  - The DeltaNet heads run in parallel on the thread pool.
- **Speed:** prompts process at about 19 tokens/s, against about 10 one token at a time.
- **Accuracy:** `prefill-check` confirms the results are bit-identical: the logits differ by 0.0, and the next 16 tokens are the same.

`chat` keeps the KV cache and DeltaNet state between messages, so each turn only processes its new text. In a 3-turn test:
- Turn 2 reused 112 cached tokens and processed only 27 new ones.
- The model remembered what was said in turn 1.

The KV cache is f16 (half the memory of f32):
- **On the GPU:** for the attention layers whose weights are in VRAM, the cache lives in VRAM and an online-softmax kernel computes attention. Each 8-warp block handles one head and one query.
- **On the CPU:** the other attention layers keep the cache in RAM, and the 16 heads run in parallel on the thread pool.
- **`--ctx`** (default 16384) sizes the GPU cache, at about 25 MB of VRAM per 1,000 tokens. The planner counts it, so at 16K, layers 0–22 stay resident and attention layers 3, 7, 11, 15 and 19 run on the GPU.
- **Going past `--ctx`** gives an error that says so. `chat` then clears the conversation and keeps running.

Measured after a 2,124-token prompt:
- Generation ran at 8.73 tokens/s, against 9.9 for a short prompt. Attention was 14.6 ms per token.
- The old f32, single-thread attention would have been about 50 ms per token at that length.
- The answer pulled the right fact out of the long prompt.

### MTP speculative decoding (`--mtp`)

older has a multi-token-prediction block (`blk.32.nextn`). With `--mtp`, each step goes like this:
1. The main model picks the next token `t0`.
2. The MTP block reads the embedding of `t0` and the main model's last hidden state, and guesses the token after it, `d`.
3. The main model runs `[t0, d]` in one batched pass.
4. If it agrees with `d`, both tokens are kept. If not, the DeltaNet states are restored from a checkpoint, the KV caches are cut back, and only `t0` is kept.

The main model decides every token, so the output is the same as without MTP. Checked byte for byte on 3 prompts and on a 3-turn chat.

How the MTP block's inputs combine can't be read from the file. Measured acceptance, out of 31–64 drafts:

| `--mtp-order` | `--mtp-hidden pre` | `--mtp-hidden post` |
|---|---|---|
| **embed-first** (default) | **94%** | 94% |
| hidden-first | 0% | 0% |

Speed with 4 CPU threads, 120 tokens:
- Without MTP: 9.7 tokens/s.
- With `--mtp`: **11.4 tokens/s**, with 86–89% of drafts accepted.

What made that possible:
- **A dedicated 2-token GPU kernel:** it reads weights at 166–205 GB/s, where the 16-token prompt kernel managed 126.
- **Fixed-size CPU VNNI kernels:** each batch size has its own version, so the accumulators stay in registers.
- **What limits it now:** the CPU layers, which run out of arithmetic speed on 2 physical cores when verifying 2 tokens.

### Adaptive drafting and lookup (`--mtp-min`, `--lookup N`)

**Adaptive MTP:**
- MTP keeps a running acceptance rate and pauses for 32 tokens when the rate drops below `--mtp-min`. The default of 0.65 is about break-even on rkb.
- While it's paused, its cache updates are queued and computed later in one batch.

**Lookup drafting (`--lookup N`, off by default):**
- **How it guesses:** when the last 4 tokens appeared earlier in the conversation, it guesses the tokens that followed them.
- **Guess length:** starts at 2, doubles after a fully accepted guess and halves after a rejection, up to N.
- **When it runs:** with MTP on, it's used only while its own rate is above 60%.

Measured in tokens/s, 150 tokens each. Every run's text is byte-identical to plain decoding:

| Prompt | Plain | `--mtp` | `--lookup 8` | both |
|---|---|---|---|---|
| Write new code | 9.77 | **11.30** | 9.49 | 11.14 |
| Rewrite code with type hints | 9.56 | **9.85** | 9.38 | 9.15 |
| Return code verbatim with a rename | 9.45 | 10.74 | **11.70** (80% accepted) | 10.49 |

Use `--mtp` normally. Use `--lookup 8` without `--mtp` when answers repeat earlier text, such as returning a whole file with small edits.

### Chained MTP drafts and CPU+GPU row sharing

**Chained drafts (`--mtp-depth N`, default 2):**
- After the first guess, the MTP block's own output hidden state and that guess give the next guess.
- The chain stops when the block's confidence is under `--mtp-min-p` (0.5).
- The chained steps' MTP cache entries are removed afterwards.
- MTP pauses itself based on whether its *first* guess lands.
- With `--mtp`, the MTP block's weights also go on the GPU, about 0.29 GB.

**Row sharing (`--pcie-frac`, default up to 0.5):**
- The last rows of each CPU-layer matrix are kept in pinned RAM, 1.15 GB for layers 22–31.
- For products of 2 or more inputs, such as draft verification and prompts, the GPU copies a share of those rows over PCIe and computes them, while the CPU computes the rest at the same time.
- The share tunes itself per batch size until both sides finish together.
- One-token products stay on the CPU. Sharing them made decoding slower (9.8 → 8.3 tokens/s), because the copy competes for the same RAM bandwidth.
- Rounding then shifts slightly from run to run, so text can differ in the last bits. Use `--pcie-frac 0` for byte-identical repeats.

Measured in tokens/s, 150 tokens, 4 threads:

| Setting | Code prompt | Story prompt |
|---|---|---|
| Plain, `--pcie-frac 0` | 9.50 | 9.44 |
| `--mtp --mtp-depth 1` | 11.28 | 9.23 |
| `--mtp --mtp-depth 2 --pcie-frac 0` | 11.93 | 8.79 |
| **`--mtp --mtp-depth 2`** (defaults) | **12.41** | 8.99 |
| `--mtp --mtp-depth 3` | 11.50 | 9.05 |

On creative prose, MTP's first guess lands only about 60–67% of the time. It pauses itself, ending about 3–5% below plain.

`--profile` prints where the forward pass spends its time: GPU products, CPU products, DeltaNet, attention and other.

The CPU layers use an AVX-512 VNNI int8 kernel:
- **How it works:** the input vector is quantized to int8 once, and each 32-value Q8_0 block is one `vpdpbusd`. `cpu-check` measured 31–35 GB/s on 4 pinned threads, against 2.7 GB/s for the old f32 code on the same 4 threads.
- **Accuracy:** quantizing the input costs about 0.3% of the largest output. Generated text is the same, and " Paris" stays on top at 64.7%, against 63.9% before.
- **Pinning:** on rkb, logical CPUs N and N+8 are the two threads of the same core. So `--cpus 6,7,14,15` means physical cores 6 and 7.

Streaming keeps the CPU free for other services on the server. It's slower than CPU offload because host-to-GPU copies on rkb top out at about 7.7 GB/s (see "PCIe ceiling" below).

Build with GPU support:

```sh
cargo build --release --features cuda
./target/release/omni gpu-check $M        # GPU vs CPU on real weights, plus GPU GB/s
./target/release/omni generate $M --prompt "..." --gpu              # default --vram-gb 7
./target/release/omni generate $M --prompt "..." --gpu --gpu-layers 20
./target/release/omni generate $M --prompt "..." --gpu --threads 4 --cpus 6,7,14,15   # recommended
./target/release/omni generate $M --prompt "..." --gpu --offload stream                # lightest on the CPU
./target/release/omni cpu-check $M --threads 4                                         # CPU kernels: accuracy and GB/s
./target/release/omni chat $M --gpu --threads 4 --cpus 6,7,14,15 --mtp                 # multi-turn chat with cached state + MTP
./target/release/omni prefill-check $M "some long text" --gpu --threads 4 --profile    # batched vs one-at-a-time
```

How streaming works:
- **At start:** the Q8_0 matrices of the layers that don't fit are copied into pinned (page-locked) RAM.
- **Staging buffers:** two buffers in VRAM, each the size of one layer (about 232 MB), take turns. While the GPU computes one streamed layer, the next one copies into the other buffer on a separate CUDA stream.
- **Ordering:** cudarc's event tracking orders the copies and kernels on the GPU, so the CPU doesn't have to wait.
- **VRAM budget:** the planner subtracts the staging buffers from `--vram-gb`, so the default of 7 keeps layers 0–21 resident.
- **Report:** at the end of a run it prints the GB resident, the GB pinned and the total copied over PCIe.

### PCIe ceiling on rkb

**Solved (2026-11-20): the IOMMU was translating the GPU's DMA.** The GPU's IOMMU group (7: the GPU and its HDMI audio) was in `DMA-FQ` mode. Switching it to passthrough raised pinned host-to-GPU copies from 7.6 to **25.3 GB/s**, full PCIe 4.0 x16. The switch needs no reboot:

```sh
sudo systemctl stop nvidia-persistenced
sudo modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia
echo 0000:01:00.1 | sudo tee /sys/bus/pci/drivers/snd_hda_intel/unbind
echo identity | sudo tee /sys/kernel/iommu_groups/7/type
sudo modprobe nvidia && sudo modprobe nvidia_uvm && sudo systemctl start nvidia-persistenced
echo 0000:01:00.1 | sudo tee /sys/bus/pci/drivers/snd_hda_intel/bind
```

This lasts until the next reboot. To make it permanent, add `iommu=pt` to the kernel command line. On the 35B, generation went from 34.5/37.5 to 37.1/38.5 tokens/s on the two test prompts, and from 37.1/37.7 to 38.1/39.8 with `--mtp`.

Before the fix, `gpu-check` measured host-to-GPU copies at **7.6 GB/s**. A standalone CUDA test gave the same with every host memory type:

| Host memory | Speed |
|---|---|
| Pinned | 7.7 GB/s |
| Write-combined | 7.6 GB/s |
| Registered | 7.6 GB/s |
| Pageable | 6.7 GB/s |

A 3060 Ti on PCIe 4.0 x16 normally gets about 24 GB/s. What's ruled out:
- **The slot:** the card is on the CPU's lanes (root port 00:01.0, not the chipset).
- **The link during generation:** `nvidia-smi` shows gen 4, x16 and P2.
- **Link errors:** no AER errors and no replays.
- **RAM:** it reads at 42 GB/s.

Not checked yet, because these need sudo or the BIOS:
- `sudo lspci -vv -s 01:00.0 | grep -E "LnkCap|LnkSta"`
- The BIOS PCIe slot speed setting on the Colorful B560M-D PRO.
- Whether the IOMMU (`dmar0` is active) slows DMA. Test by booting once with `intel_iommu=off`.

At 24 GB/s, streaming would reach about 6–7 tokens/s.

How the CUDA backend works so far:
- **Where the matrices go:** the Q8_0 weight matrices of the GPU layers and the output head go on the card. The kernels are compiled at startup with NVRTC, through `cudarc`.
- **Matrix products:** they run on the GPU at 210–240 GB/s. The GPU's results match the CPU's to about 5e-7, and generated text is identical to the CPU-only run.
- **Everything else stays on the CPU** for now: norms, DeltaNet state, attention and the KV cache. Each product copies a small vector over PCIe.
- **Out of VRAM:** putting every layer on the card fails cleanly. The error names the tensor, its size and how much is already on the GPU.

Built in pure Rust as an experiment. There's no Python or llama.cpp reference. Instead, correctness is checked from inside the engine:
- `top` shows the next-token probabilities.
- `--trace` shows each layer's hidden-state RMS.
- Every layer checks its output for NaN and inf, and the error names the layer.

| Part | Status |
|---|---|
| GGUF reader | works |
| Model config | works |
| GPU/CPU layer planner | works |
| CPU kernels | work |
| Gated DeltaNet | works |
| Gated attention | works |
| Byte-level BPE tokenizer, with special tokens | works. Round-trips exactly. |
| Chat generation, greedy | works |
| CUDA backend | matrix products on the GPU work; the rest of each layer is still on the CPU |
| Fast CPU kernels | work. AVX-512 VNNI and AVX2 are picked automatically, with plain int8 and f32 reference fallbacks. |

## Older-35B (MoE, Q4_K_M) on rkb

The engine also runs the 35B mixture-of-experts model, `qwen35moe`:
- **Layers:** 40, with hidden size 2048.
- **Experts:** 256 per layer, 8 used per token, plus a shared expert.
- **File:** `Older-35B-Q4_K_M.gguf`, 21.7 GB, using the Q4_K and Q6_K formats.

```sh
M=~/models/Older-35B-Q4_K_M.gguf
./target/release/omni chat $M --gpu --threads 4 --cpus 6,7,14,15 --vram-gb 8.2
```

`--vram-gb 8.2` lets the expert cache use the whole card: rkb has no display on it. The default, 7.0, leaves room for one.

**Placement** (8 GB card, at most 18 GB of RAM, 4 threads):

| Where | What | Size |
|---|---|---|
| VRAM | attention and DeltaNet matrices, shared experts, routers, layer norms, output head, KV cache (16K), DeltaNet state | ~1.8 GB |
| VRAM | expert cache: 73 of 256 experts per layer (with `--vram-gb 8.2`; 64 at the default 7.0) | 6.0 GB |
| Pinned RAM | 16 staging buffers for expert loads | 33 MB |
| RAM (memory-mapped, computed by the CPU) | the other experts | up to 15 GB (9–11 GB measured) |
| SSD | nothing | n/a |

**How it runs:**
- **Generation keeps the hidden state on the GPU.** Each MoE layer downloads only its normed input and router logits, since routing and the CPU experts need them, and uploads only the CPU experts' sum. Norms, residual adds, DeltaNet and summing the MoE outputs stay on the GPU. Batches over 8 tokens (prompt chunks) take the per-layer path. `OMNI_RESIDENT=0` forces the per-layer path.
- **Expert cache:** it fills on misses. Then, every 4 MoE calls per layer, the most-used uncached expert replaces the least-used cached one if its decayed use count is higher by more than 2. `OMNI_CACHE=rounds,every,count` or `OMNI_CACHE=lfu,decay,margin,loads` overrides this.
- **Expert loads are asynchronous.** The CPU copies the expert into a pinned buffer, then the copy stream DMAs it to VRAM, ordered by cudarc's event tracking. On the resident path, the load runs while the GPU works on the next layer, not before the MoE sum. File pages of experts copied to VRAM are released, which keeps RAM down.
- **MoE layer:** the GPU runs the shared expert and the cached experts, as one job table and two fused kernels. At the same time the CPU runs the missed experts, each matrix split into (threads / 2) row chunks. `OMNI_EXPERT_SPLIT` overrides that.
- **DeltaNet:** it runs entirely on the GPU. Its state stays in VRAM, and the projections, conv, recurrence, gated norm and output projection are chained there.
- **MTP (`--mtp`):** the MTP block (layer 40) runs on the GPU, with its own KV cache and expert-cache layer. Verify passes take DeltaNet snapshots inside the conv and recurrence kernels, one per draft token. A rejected draft is then undone with a device copy, not a re-run. See "MTP on the 35B" below.

**Measured speed** (300-token code answer, then a 2,124-token prompt):

| Step | Tokens/s |
|---|---|
| First working version | 7.3 |
| Page cache warm | 10.9 |
| CPU experts: one task per expert | 11.8 |
| Router f32 matvec in place, multi-threaded | 14.8 |
| K-quant GPU kernels: input staged in shared memory, 8-byte loads (2× kernel speed) | 16.7 |
| Routers on GPU + finer CPU expert tasks | 19.7 |
| Fused MoE kernels | 22.2 |
| Faster expert swapping (hit rate 53% → 62%) | ~23 |
| DeltaNet on the GPU | 28.1 |
| Norm weights cached | **29.3** |

**Second round** (600-token LRU-cache answer, warm page cache, `--vram-gb 8.2` from step 2 on):

| Step | Tokens/s |
|---|---|
| Start of the round (64 cached experts per layer) | 28.8 |
| Expert cache grown to 70 per layer (`--vram-gb 7.8`) | 30.1 |
| Asynchronous expert loads through pinned staging (0.27 → 0.17 ms per load) | 32.4 |
| CPU experts split into row chunks (2 per matrix) | ~33 |
| Hidden state kept on the GPU between layers | ~33.5 |
| No memset on kernel output buffers | ~34 |
| Cache upkeep moved behind the next layer's GPU work; swaps spread as 1 per 4 calls; 300 MB margin (73 per layer) | **34.0–34.6** |

A second prompt (TCP congestion control, 500 tokens) runs at 36–37 tokens/s. Prompts read at 101 tokens/s on an 1,821-token prompt (up from 52), and the detail buried in it was found. Chat memory and `/reset` still work. RAM peaked at 10.6 GB.

**MTP on the 35B** (lossless; `--mtp` defaults to depth 1 and pause threshold 0.4 on MoE models):

| Prompt (500 tokens, two runs each) | Plain | `--mtp` | Draft acceptance |
|---|---|---|---|
| LRU cache code + explanation | 34.5 tokens/s | 37.1 tokens/s (+7.5%) | 92% |
| TCP congestion control (prose) | 37.5 tokens/s | 37.7 tokens/s | 77% |

- **Exactness test:** with the expert cache frozen (`OMNI_CACHE=rounds,1000000000,0`, the same 4 slots per layer in both runs), 200 tokens with depth-2 drafts and rollbacks came out identical to plain decoding.
- **Why the gain is small:** even at 92% acceptance, a 2-token verify pass costs ~52 ms against ~28 ms for one token. Only the GPU half of the work spreads over the batch. Each verified token still needs its own missed experts on the CPU, so CPU time doubles with 2 tokens. The draft step itself costs ~4 ms.
- **Depth sweep:** depth 1/2/3 ran at ~37/35/33 tokens/s. Deeper chains add CPU work per pass faster than they add accepted tokens.
- **VRAM cost:** the MTP layer, its KV cache and the snapshots take 4–5 experts per layer off the cache (73 → 69). One snapshot is about 61 MB across the 30 DeltaNet layers.
- **Lookup drafting** (`--lookup N`) uses the same snapshots. Verify passes on the GPU path carry at most 7 drafts.

**Hot-expert preload.** After each answer, the experts in the VRAM cache are written with their use counts to `MODEL.hot` next to the model file (28 KB). At the next start they are loaded before the first token, in 0.5 s. `--no-hot-experts` turns this off. The list is tied to the model file by its size. A list saved with `--mtp` also covers the MTP layer, and runs without `--mtp` skip that layer.

| 300-token answer | Speed | Hit rate |
|---|---|---|
| Cold start (empty cache) | 28.2 tokens/s | 65% |
| Same prompt, preloaded | 37.3 tokens/s | 72% |
| Different topic, preloaded | 35.1 tokens/s | 69% |

**Streaming tier (`--stream-gb N`, experimental, off by default).** This is the Betelgeuse idea: missed experts held in pinned RAM are DMA'd into a 24-slot VRAM ring and run on the GPU, while the CPU runs the rest.
- **How the split is chosen:** a cost model weighs whole CPU rounds (0.19 ms each, 2 experts per round on 4 threads) against 0.085 ms per 2 MB copy at 25 GB/s.
- **How it fills:** at most 1 expert per MoE call, replacing the least-used entry only when the newcomer is used more by over 2. The tier's contents are saved in the hot-expert list. VRAM cache swaps copy straight from the tier.

| 500-token prompts | Tokens/s | Peak RAM |
|---|---|---|
| Off | 34.5–34.6 / 36.4–37.0 | 8.9–10.2 GB |
| 3 GB tier | 35.9 / 36.2 | 13.2–14.1 GB |
| 4 GB tier | 35.4–37.7 / 36.3–38.3 | 14.4–15.6 GB |
| 8 GB tier | 30.4 | 18.3 GB (over the 18 GB cap) |

- **The gain is small (+3–6%) for 4–5 GB of extra RAM.** Only ~16 of ~100 missed experts per token reach the GPU. The tier holds 49 of the ~180 missed experts per layer, and moving one expert off the CPU saves time only when it removes a whole CPU round.
- **The first version split by a fixed share and refilled up to 2 experts per call.** It ran slower (28–32 tokens/s) from 15,000 tier fills (2 MB memcpys) in 500 tokens.

**MTP and the tier together are the fastest setup.** An MTP verify pass has about twice the missed experts per layer, so moving some of them to the GPU saves whole CPU rounds.

| 500-token prompts (LRU / TCP) | Tokens/s | Peak RAM |
|---|---|---|
| Plain | 36.3 / 39.6 | 8.8–10.3 GB |
| `--mtp` | 35.5 / 37.6 | 10.2–10.8 GB |
| `--stream-gb 4` | 36.5 / 39.0 | 14.5–15.6 GB |
| `--mtp --stream-gb 4` | **41.0 / 40.3** | 15.0–16.0 GB |

**Coding check** (`eval/`: 8 Python tasks with hidden tests, greedy, `eval/run.sh LABEL [flags]`). The tests were checked against reference solutions first.

| Task | Off | `--stream-gb 4` | `--mtp --stream-gb 4` |
|---|---|---|---|
| merge_intervals | pass 7/7 | pass 7/7 | pass 7/7 |
| lru_cache (O(1), timed) | pass 5/5 | pass 5/5 | pass 5/5 |
| parse_duration | fail 7/12 | fail 7/12 | fail 7/12 |
| top_k_frequent | pass 5/5 | pass 5/5 | pass 5/5 |
| dijkstra | pass 5/5 | pass 5/5 | pass 5/5 |
| roman (round trip 1–3999) | pass 9/9 | pass 9/9 | pass 9/9 |
| balanced | pass 9/9 | pass 9/9 | pass 9/9 |
| calc (own parser, no eval) | fail 13/17 | pass 17/17 | pass 17/17 (\*) |
| Speed (all tokens) | 34.7 tokens/s | 36.3 tokens/s | **40.4 tokens/s** |

\* At 900 tokens the answer was cut off inside its code block. A rerun with `--max-tokens 1500` wrote 805 tokens and passed.

- **parse_duration fails in both:** the regex requires a number before every unit, so "45s" and "1h30m" are rejected.
- **calc without the tier:** the unary-minus branch returns a value without its position, which crashes on "-3 + 5".
- **calc with the tier:** that run wrote the branch correctly. Expert placement changes the float results slightly, so greedy decoding can flip a token. This is one sample, not a quality difference between the modes.
- **Code style:** clean (docstrings, small helpers, standard idioms). dijkstra skips the stale-heap-entry check, which is correct but slower.

**8-bit KV cache (`--kv8`).** Keys and values are stored as int8 with one f16 scale per 32 values, the Q8_0 layout: 272 bytes per head row against 512 for f16. That's about 10.6 KB per token across the 10 attention layers, against 20 KB.

| Check | f16 KV | `--kv8` |
|---|---|---|
| KV VRAM at 16K / 32K | 0.34 / 0.67 GB | 0.18 / 0.36 GB |
| " Paris" after "The capital of France is" | 49.4% | 49.9% |
| 9,447-token prompt, 3 facts at different depths (`--ctx 32768`) | 3/3 | 3/3 |
| Coding tasks (with `--mtp --stream-gb 4`) | 7/8 | 7/8 (same tasks) |

- **Not bit-identical.** With the expert cache frozen, a 250-token answer matched for 118 characters, then took a different but equally valid docstring style.
- **Speed is unchanged or better:** freeing VRAM leaves room for more cached experts.

| `--mtp --stream-gb 4`, 500-token prompts | Tokens/s | Experts per layer |
|---|---|---|
| f16 KV, `--ctx 16384` | 36.6 / 38.0 | 69 |
| `--kv8`, `--ctx 16384` | 40.7 / 39.6 | 71 |
| `--kv8`, `--ctx 32768` | 39.5 / 37.8 | 69 |

Run-to-run spread on rkb is ±2 tokens/s. In short, `--kv8 --ctx 32768` doubles the context for the same VRAM and speed as f16 at 16K.

**What the trace simulator showed.** `OMNI_ROUTE_TRACE=path` records every routing decision, and `omni cache-sim path --slots N` replays a trace against cache policies:
- **Best possible:** at 70 slots, Belady's optimum would hit 88–89% of lookups, against 67–72% for the current policy.
- **Recency matters.** Short-memory LFU (decay 0.98 per token) and LRU beat long-memory counts.
- **But loads cost real time.** Each load costs about as much as a CPU miss (~0.17 ms), so LRU's extra hits are eaten by 30–48 loads per token.
- **The simulator's winner lost live.** LFU (0.98, margin 2, 1 load per call) scored best on misses + loads, but ran 1–2 tokens/s slower. One fewer miss rarely shortens a layer: the CPU experts finish in steps of whole row chunks across the threads.

**Tried and reverted:**
- **Upkeep copies alongside the CPU experts:** with only 4 CPUs allowed, they compete, and speed dropped to 24.9 tokens/s.
- **Finer CPU splits:** 4 or 8 row chunks per matrix ran at 30.2/32.8 and 28.2/30.7 tokens/s, against 32.2/34.2 for 2 chunks, because of per-task overhead.
- **A 200 MB VRAM margin:** slower than 300 MB, likely from allocator pressure.

**Where the ~29 ms per token goes** (profile, 600-token run; GPU times show up where the host waits for them):

| Part | Per token |
|---|---|
| CPU experts (~32% of lookups miss VRAM) | 12.5 ms |
| Router sync: waits for the queued DeltaNet layer, norm and router kernels | 6.3 ms |
| GPU products outside DeltaNet (output head, attention) | 4.3 ms |
| MoE bookkeeping (job tables, upload, kernel launches) | ~1.7 ms |
| DeltaNet launches | 1.7 ms |
| Attention | 0.9 ms |

## Server for harnesses (`omni serve`)

`omni serve` speaks the OpenAI chat API, so harnesses such as Hibiscus can
use the model:

- `POST /v1/chat/completions` (also `/chat/completions`), with streaming,
  tool calls and `reasoning_content`
- `GET /v1/models`

```sh
./target/release/omni serve \
  qwen4-35b=$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --port 8090 --think --gpu --threads 4 --cpus 6,7,14,15 \
  --vram-gb 8.2 --kv8 --ctx 131072 --park-gb 2 \
  --mtp --mtp-depth 2 --stream-gb 8
```

For a model split into parts, give the first part. With a single model, the path alone is enough (plus `--name` to set
its name). With Qwen4, `--mtp` needs the file `mtp-*.gguf` in the model's folder, and `--lookup` doesn't work: the
server says so and stops. Chats saved without `--mtp` can't be loaded with it; the server deletes them.

To keep it running across reboots and crashes, install it as a systemd user
service (`deploy/omni-serve.service`, with the 19 GB RAM cap and a restart
15 s after a failure):

```sh
cp deploy/omni-serve.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now omni-serve
sudo loginctl enable-linger $USER   # start at boot without logging in
```

After rebuilding, `systemctl --user restart omni-serve` loads the new binary.

How it works:

- **Several models, one in memory.** Each `NAME=PATH` is listed in
  `/v1/models`, and a request picks one by its `model` name. The first model
  loads at start. A request for another model unloads the current one (GPU
  memory, pinned buffers and the file's RAM pages) and then loads the
  requested one, so memory use stays that of a single model. The swap takes
  about 15 s, and the conversation is read again on the new model. If the new
  model fails to load, the request gets the error and the previous model
  loads again. A name the server doesn't have gets a 404 `model_not_found`.
- **Model list for discovery.** `/v1/models` gives each model's
  `context_length`, `supported_parameters` (`tools`, `reasoning`, ...) and
  `architecture.input_modalities` (`text`), the fields OpenRouter's list uses.
- **One request at a time.** A single worker thread owns the model. Other
  requests wait in a queue, first come first served.
- **Several chats kept (`--chats`, default 4).** A request that extends a kept
  chat (its history plus new messages) only reads the new part. One chat's
  state is on the GPU; when a request continues another one, the current
  chat's KV caches and DeltaNet states are copied to RAM ("parked") and the
  other's are copied back, which takes well under a second instead of reading
  the whole chat again. Parked chats use up to `--park-gb` (default 3) of RAM;
  the least recently used chat is dropped past that or past `--chats`. A
  request that extends no kept chat starts a new one.
- **Save points (Qwen4).** 30 of the 40 layers keep a running state that can't
  be cut back, so the server copies it to RAM on the way: every 4096 tokens of
  a prompt, at its end, and before each new message (at least 512 tokens
  apart, 66 MB each). A prompt that is the same up to a save point goes on from
  there, for example with an edited message or another question about the same
  text. The chat it came from is kept too. When the client stops an answer, the
  chat goes back to the save point before it. A chat keeps up to 8, closer
  together near its end. They count towards `--park-gb` and aren't saved to
  disk, so after a restart a kept chat can only be continued.
- **Saved tool block.** With tools, the prompt starts with the tool list and
  its rules, the same in every chat of a harness. The first chat reads it and
  saves the state at its end; later new chats with the same tools start from a
  copy and only read the rest (the harness's own system text and messages).
  It's kept in RAM per loaded model and read again after a model swap or a
  restart.
- **Progress in the log.** Reads over 4096 new tokens log a line every 4096
  tokens, so a long read shows it's moving.
- **Reads finish even if the client leaves.** A harness that times out during
  a long read (Hibiscus gives up after 10 minutes) drops the connection, but
  the read goes on to the end and the chat is kept. The retry sends the same
  prompt, so it starts answering at once.
- **Grouped attention kernel.** The 16 query heads share 2 KV heads. The GPU
  attention reads each KV tile once per KV head and uses it for its 8 query
  heads, instead of once per query head, and splits long ranges over more
  blocks when few tokens are in flight. On a 13,301-token prompt it wrote
  8.5 tokens/s against 5.3 for the old kernel; reading was unchanged (51 vs
  54 tokens/s), so reading is limited elsewhere (the CPU experts).
  `OMNI_ATTN=old` runs the old kernel, for comparison.
- **Chats saved to disk.** After 15 s without requests, and before a model
  swap, changed chats, the saved tool block and the answer texts are written
  to `<model>.chats/` next to the model file (each file written under a
  temporary name, then renamed). When the model loads, the newest `--chats` of
  them are loaded, so chats survive restarts and swaps. A file saved for
  another model file or with other settings (`--kv8`, `--mtp`, `--ctx`) is
  skipped and deleted. Measured: a short chat saves and loads in 0.1 s
  (~66 MB, mostly DeltaNet state; the KV part grows by ~12 KB per token).
- **Answers come back in the client's own form.** Clients often drop the
  reasoning or re-serialize tool arguments. The server remembers the exact
  text of each answer, keyed by its content and tool calls, and uses that text
  when the answer comes back, so the reuse still matches.
- **Tool calls.** Tools go into the system turn the way the model's chat
  template does it. The model's `<tool_call><function=...><parameter=...>`
  blocks become OpenAI `tool_calls`. Parameters declared as strings stay
  strings; others are parsed as JSON.
- **Thinking** is off unless `--think` is given or the request sets
  `chat_template_kwargs.enable_thinking`, `enable_thinking`, or a
  `reasoning_effort` other than `none`. Qwen4 has three levels, `low`, `high` and `xhigh`, and uses `high` when the
  request names none.
- **Sampling.** At `temperature` 0, or without one, the most likely token is
  taken every time. Above 0 it's drawn from the likeliest tokens that make up 95%
  together. Values from 0.7 to 2 count as 0.7, because higher ones mix other
  languages into the text. `top_p` is ignored.
- While a model loads or a long prompt is read, the stream sends SSE comments
  (`: loading the model`, `: reading prompt 512/4000`) to keep the connection
  alive.

Measured on rkb with older 35B, `--mtp --stream-gb 4`: 37.3 tokens/s warm on a 500-token
answer, the same as `generate`. A tool-call round trip where the client sent
the answer back without its reasoning reused 397 of 447 prompt tokens.

## Commands

The full commands are further down. These are the experiment tools:

```sh
M=~/models/Older-9B-Q8_0.gguf
./target/release/omni tokenize $M "Hello world"
./target/release/omni top $M "The capital of France is" --n 5
./target/release/omni generate $M --prompt "Explain why the sky is blue." --max-tokens 80
./target/release/omni generate $M --prompt "..." --think        # let it reason first
./target/release/omni top $M "..." --trace                      # per-layer RMS on stderr
./target/release/omni top $M "..." --head-map interleave --q-layout halves   # try other layouts
```

## Findings

**1. Norm weights are stored ready to use.**
- The RMSNorm weights are centred near 1.0. `output_norm` is around 2.1. That means the file stores them ready to multiply, so there's no `1 + w` step.
- `ssm_a` is all negative, so it's stored as `-exp(A_log)`.
- Measured with `omni stats`.

**2. Two layouts can't be read from the file, so I tested all four combinations.**

On "The capital of France is":

| DeltaNet head map | attn_q layout | Top prediction |
|---|---|---|
| interleave | per-head | " a" (34%) |
| interleave | halves | "\n\n" (28%) |
| **tile** | **per-head** | **" Paris" (64%)** |
| tile | halves | "\n" (82%) |

The defaults are now tile and per-head:
- **Tile:** value head h uses key head h % 16.
- **Per-head:** each head's 256 query values are followed by its 256 gate values.

**3. A chat answer comes out correct.**
- The prompt was "Explain in two sentences why the sky is blue."
- The answer was right, and it stopped by itself at `<|im_end|>`.
- Speed was 1.34 tokens/s on the i7-11700 with the simple CPU kernels, with nothing on the GPU yet.

## Commands

```sh
cargo build --release

# Metadata and config. Reads the header only, so the first ~11 MB of the file is enough.
./target/release/omni inspect Older-9B-Q8_0.gguf

# Which layers go where, and the expected speed
./target/release/omni plan Older-9B-Q8_0.gguf --vram-gb 6
./target/release/omni plan Older-9B-Q8_0.gguf --gpu-layers 16 --ctx 32768

# Load the real weights and run embedding, one FFN and the output head on the CPU
./target/release/omni ffn-check Older-9B-Q8_0.gguf --layer 0
```

Weights: (link removed). The repo has Q4_K_M, Q5_K_M, Q6_K, Q8_0 and BF16 files. The engine reads Q8_0, F32, F16 and BF16 today. K-quants come later.

## What the model file contains (Q8_0, 9.79 GB)

- **Architecture:** `qwen35`. 33 blocks: 32 layers plus 1 multi-token-prediction (`nextn`) block.
- **Layer types:** layers 3, 7, 11 … 31 are gated full attention. The other 24 are Gated DeltaNet.
- **Attention layers:** 16 query heads and 4 KV heads, each of size 256. RoPE is applied to the first 64 dims only, with base 1e7. The query projection also produces an output gate.
- **DeltaNet layers:** 16 query/key heads and 32 value heads, each of size 128. A causal conv with kernel 4 runs over q, k and v. The decay comes from `ssm_a`, `ssm_alpha` and `ssm_dt.bias`, the write strength from `ssm_beta`. The output goes through a gated RMSNorm, then `ssm_out`.
- **FFN:** SwiGLU, 4096 → 12288 → 4096.
- **Vocabulary:** 248,320 tokens, GPT-2-style BPE (`tokenizer.ggml.pre = qwen35`). The chat template is stored in the file.
- **Embedding and output head:** about 1.08 GB each at Q8_0. The embedding stays in RAM because only one row is read per token. The output head goes on the GPU first because all of it is read for every token.

## The 6 GB GPU plan for Q8_0

| | Layers | Size |
|---|---|---|
| GPU | layers 0–19 + output head | 5.88 GB |
| CPU | layers 20–31 + embeddings | 3.96 GB |

Each token reads 5.68 GB on the GPU and 2.76 GB from RAM. That gives an upper bound of about **14 tokens/s**, and the RAM part sets most of it. Q6_K would put almost everything on the GPU and be roughly twice as fast.

## Roadmap

1. **Done:** the two token mixers on the CPU, in f32. The layouts were settled by experiment (see Findings).
2. **Done:** tokenizer, chat template, greedy generation, and the thinking on/off switch.
3. **Done:** batched prompt processing, and a chat command with the state cached across turns.
3b. **Done:** f16 KV cache, threaded CPU attention, and a GPU KV cache with GPU attention.
3c. **Done:** MTP speculative decoding (`--mtp`).
3d. **Next:**
   - A faster GPU matvec kernel.
   - Faster prompt processing for long inputs. 2,000 tokens takes about 2 minutes, mostly in CPU products.
   - Drafting 2+ tokens per step.
4. **CUDA backend** (`--features cuda`, using `cudarc`).
   - Q8_0 matvec, RMSNorm, the DeltaNet update and attention kernels.
   - Run the layers the plan assigns to the GPU on the GPU, and copy the hidden state over PCIe at the split point. That's 16 KB per token.
5. **Faster CPU layers:** an AVX2 int8 dot product. Quantise the activations to Q8 once per matvec.
6. **K-quants** (Q6_K, Q4_K_M), so you can trade quality for speed.
7. **OpenAI-compatible API** with `axum`.
8. **Later:** MTP speculative decoding using the `nextn` block, and image input from the `mmproj` file.

## Notes

- **Where it runs:** development happens on a Mac, which has no CUDA. Build the `cuda` feature and run speed tests on the PC with the 3060 Ti.
- **Speed numbers:** the planner's speeds are memory-bandwidth estimates. Real numbers come from step 4.
