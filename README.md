# Omni

Omni runs a 35-billion-parameter AI model, Qwen4-35B-A3B, on a home PC with an 8 GB graphics card. It's written in Rust, with its own programs for the card (CUDA), and serves the OpenAI chat API.

The model file is 32.9 GB, four times the card's memory. Omni keeps the busiest parts on the card, the others in RAM, and a large lookup table on the SSD.

| On an RTX 3060 Ti, 32 GB RAM | Result |
|---|---:|
| Writing, five short prompts | about 55 tokens/s |
| Reading a 30,400-token text | 1,190 tokens/s |
| Reading a 130,381-token text | 1,124 tokens/s |
| Writing after those 130,381 tokens | 43 tokens/s |
| Hidden facts found in that text | 5 of 5 |
| Coding tasks solved, with thinking | 8 of 8 |
| Coding tasks solved, without thinking | 7 of 8 |

## How it fits

Each layer of the model has 256 small parts called experts, and each token uses 8 of them. Only the experts move around. The other layers stay on the card.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/memory-dark.svg">
  <img src="docs/images/memory-light.svg" width="640" alt="Where the model lives. Graphics card, 8 GB: 67 of 256 experts per layer, the shared layers and the chat. RAM: 110 more experts per layer that the card can copy at 25.3 GB per second, the rest for the CPU, and other chats. SSD: the 32.9 GB model file with an 11.5 GB word table.">
</picture>

When a token needs an expert that isn't on the card, there are two ways to go on. The card copies it from RAM, or the CPU computes it. Omni measures what both cost on your PC and splits the work so they finish together.

## What it can do

- Texts up to 131,072 tokens
- Streaming, tool calls and three thinking levels
- Several chats, kept in RAM and saved to disk, so they're still there the next time the server starts
- Save points in long texts, so a new question doesn't read the whole text again

## Start it

You need an NVIDIA card, the CUDA toolkit and the [Q4_K_M model file](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF). For faster writing, put the matching `mtp-*.gguf` file in the same folder.

```sh
cargo build --release --features cuda

./target/release/omni serve qwen4-35b=PATH/TO/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --port 8090 --gpu --threads 4 --vram-gb 8.2 --kv8 --ctx 131072 \
  --mtp --mtp-depth 2 --stream-gb 8 --park-gb 2
```

Then point any app that speaks the OpenAI API at `http://localhost:8090/v1`. All options are in [docs/server.md](docs/server.md).

## Limits

- Tested on one card, the RTX 3060 Ti, and on Linux only
- One request at a time; others wait
- No images
- `temperature` stops at 0.7, because higher values mixed other languages into the text

## More

- [What we learned](docs/findings.md): the measurements, and the ideas that didn't work
- [docs/server.md](docs/server.md): server options and how chats are kept
- [docs/qwen4-plan.md](docs/qwen4-plan.md): the full log of plans and tests
- [docs/older-models.md](docs/older-models.md): the older models this engine started with
