![Omni: a 35B model on an 8 GB card](docs/images/banner.png)

# Omni

Omni is a local inference engine that runs a 35-billion-parameter AI model, Qwen4-35B-A3B, on a home PC with an 8 GB graphics card. It's written in Rust, with its own programs for the card (CUDA), and serves the OpenAI chat API.

The model file is 32.9 GB, four times the card's memory. Omni keeps the busiest parts on the card, the others in RAM, and a large lookup table on the SSD.

| On an RTX 3060 Ti, 32 GB RAM | Result |
|---|---:|
| Writing, five short prompts | about 55 tokens/s |
| Writing code, short chat | 63 tokens/s |
| Writing code after 115,000 tokens | 55 tokens/s |
| Rewriting a whole file | about 135 tokens/s |
| Reading a 30,400-token text | 1,190 tokens/s |
| Reading a 130,381-token text | 1,124 tokens/s |
| Hidden facts found in that text | 5 of 5 |
| Coding tasks solved, with thinking | 8 of 8 |
| Coding tasks solved, without thinking | 7 of 8 |
| HumanEval coding tasks solved, without thinking | 152 of 164 |
| SQL database built by the AI, hidden tests passed | 112 of 114 |
| Harder features added to it, hidden tests passed | 38 of 41 |

## Benchmark

A 35B model used Omni and the Pi coding tool to build a small SQL database on its own. It worked for 76 minutes, and the engine didn't fail once.

![A 35B model coding for 76 minutes on an 8 GB card: no failed requests out of 180, 62 tokens per second, a longest chat of 115K tokens, 98% of the chat not read again](docs/images/bench-engine.png)

The finished database passed 112 of 114 hidden tests, and 38 of 41 for harder features added later. [docs/benchmark.md](docs/benchmark.md) has the full results and what failed.

## It reads pictures

Send a screenshot, a chart or a page design with your question. In this test, Omni and the Pi coding tool got a screenshot of a failing test, fixed the file and ran the test again. It passed.

![Show it a screenshot: it finds the wrong line and writes the fix. A full HD screenshot takes 8 seconds to read, and the next question under 1 second](docs/images/pictures.png)

Pictures need one more file, 0.6 GB. `omni setup` downloads it, and [Send pictures](#send-pictures) shows how to do it yourself.

## How it fits

Each layer of the model has 256 small parts called experts, and each token uses 8 of them. Only the experts move around. The other layers stay on the card.

![Where the 256 experts of a layer are kept](docs/images/memory.png)

When a token needs an expert that isn't on the card, there are two ways to go on. The card copies it from RAM, or the CPU computes it. Omni measures what both cost on your PC and splits the work so they finish together.

## What it can do

- Texts up to 131,072 tokens
- Streaming, tool calls and three thinking levels
- Pictures: ask about a screenshot, a chart or a page design
- Several models on one port: each request picks one by name
- Several chats, kept in RAM and saved to disk, so they're still there the next time the server starts
- Copying ahead: rewriting a file from the chat is about twice as fast as writing new text
- Save points in long texts, so a new question doesn't read the whole text again

## Install

You need a Linux PC with:

- an NVIDIA card with 6 GB of memory or more, and driver 550 or newer
- 16 GB of RAM or more; 32 GB is best
- 40 GB of free space on an SSD

```sh
curl -fsSL https://github.com/Rekabytes-Enterprise/omni-rs/releases/latest/download/install.sh | sh
omni setup
omni start
```

`omni setup` checks the PC, downloads the model (35 GB), tests it, and offers to add Omni to Pi and OpenCode. A download that stops goes on from the same place when you run it again. `omni start` picks the options that fit the PC. If the terminal can't find `omni`, open a new one.

Any other app that speaks the OpenAI API can use `http://localhost:8090/v1`. Only your own PC can connect. To let other devices in, set a key: `omni start --host 0.0.0.0 --api-key YOUR_KEY`.

To update, run the first line again. Each version is on the [releases page](https://github.com/Rekabytes-Enterprise/omni-rs/releases).

Smaller PCs work, but slower. This was measured on the same PC, with less memory allowed:

| | Writing code |
|---|---:|
| 8 GB card, 32 GB RAM | about 70 tokens/s |
| 6 GB card, 32 GB RAM | about 64 tokens/s |
| 8 GB card, 16 GB RAM | 20 to 32 tokens/s |

### Build it yourself

You need Rust, an NVIDIA card, the CUDA toolkit and the [Q4_K_M model file](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF). For faster writing, put the matching `mtp-*.gguf` file in the same folder.

```sh
cargo build --release --features cuda

./target/release/omni serve qwen4-35b=PATH/TO/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --port 8090 --gpu --threads 4 --vram-gb 8.2 --kv8 --ctx 131072 \
  --mtp --mtp-depth 2 --stream-gb 8 --park-gb 2
```

All options are in [docs/server.md](docs/server.md).

### Send pictures

`omni setup` turns this on. If you start the server yourself, download [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (0.6 GB) and add it:

```sh
  --images PATH/TO/mmproj-Qwen4-35B-A3B-Q8_0.gguf
```

Apps send pictures the way the OpenAI API does it, as an `image_url` with a `data:image/png;base64,...` address. A full HD screenshot takes 2,040 tokens and about 8 seconds to read. Questions after that don't read it again.

### Use several models

Give each model a name, and list them all when you start the server:

```sh
./target/release/omni serve qwen4-35b=PATH/TO/FIRST.gguf my-model=PATH/TO/SECOND.gguf \
  --port 8090 --gpu --threads 4 --vram-gb 8.2 --kv8 --ctx 131072 \
  --mtp --mtp-depth 2 --stream-gb 8 --park-gb 2
```

The first one loads at the start. After that, the `model` name in each request picks the model. Only one is in memory at a time, so switching between two 33 GB models takes about 25 seconds. Each model needs its own folder, with its own `mtp-*.gguf` file.

## Limits

- Tested on one card, the RTX 3060 Ti, and on Linux only
- One request at a time; others wait
- PNG and JPEG pictures only, no video. A picture larger than about full HD is made smaller first
- `temperature` stops at 0.7, because higher values mixed other languages into the text

## More

- [Benchmark](docs/benchmark.md): the coding tests, the scores and what failed
- [What we learned](docs/findings.md): the measurements, and the ideas that didn't work
- [docs/server.md](docs/server.md): server options and how chats are kept
- [docs/qwen4-plan.md](docs/qwen4-plan.md): the full log of plans and tests
- [docs/older-models.md](docs/older-models.md): the older models this engine started with

## License

Omni has the [MIT license](LICENSE). The model has its own license, Apache 2.0.
