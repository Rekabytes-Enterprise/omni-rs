![Omni: a 35B model on an 8 GB card](docs/images/banner.png)

# Omni

Omni is a local inference engine that runs a 35-billion-parameter AI model, Qwen4-35B-A3B, on a home PC with an 8 GB graphics card. It's written in Rust, with its own programs for the card (CUDA), and serves the OpenAI chat API. It also runs a second, smaller model, Inkling 2 Mini.

The Qwen4 file is 32.9 GB, four times the card's memory. Omni keeps the busiest parts on the card, the others in RAM, and a large lookup table on the SSD.

| Qwen4-35B-A3B on an RTX 3060 Ti, 32 GB RAM | Result |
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

![A 35B model coding for 76 minutes on an 8 GB card: no failed requests out of 180, 62 tokens per second, a longest chat of 115K tokens, 98% of the chat remembered](docs/images/bench-engine.png)

The finished database passed 112 of 114 hidden tests, and 38 of 41 for harder features added later. [docs/benchmark.md](docs/benchmark.md) has the full results and what failed.

Inkling 2 Mini did the same two jobs. It was slower and passed fewer tests, but its download is half the size:

| | Qwen4-35B-A3B | Inkling 2 Mini |
|---|---:|---:|
| Download | 35 GB | 18 GB |
| Writing speed in this test | 62 tokens/s | 36 tokens/s |
| SQL database, hidden tests passed | 112 of 114 | 100 of 114 |
| Harder features, hidden tests passed | 38 of 41 | 25 of 41 |

## It reads pictures

Send a screenshot, a chart or a page design with your question. In this test, Omni and the Pi coding tool got a screenshot of a failing test, fixed the file and ran the test again. It passed.

![Show it a screenshot: it finds the wrong line and writes the fix. A full HD screenshot takes 8 seconds to read, and the next question under 1 second](docs/images/pictures.png)

`omni setup` downloads the file this needs. [docs/server.md](docs/server.md#pictures) shows how apps send a picture.

## How it fits

Each layer of Qwen4 has 256 small parts called experts, and each token uses 8 of them. Inkling has 128 in each layer, and works the same way. Only the experts move around. The other layers stay on the card.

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

## What you need

This is the setup we tested. We haven't tested smaller PCs or other cards yet, so we don't list them.

| | |
|---|---|
| System | 64-bit Linux |
| Card | NVIDIA with 8 GB, driver 580 |
| RAM | 32 GB, with 19 GB free |
| Free space | 40 GB, on an NVMe SSD |

Other programs can use up to 12 GB of the RAM. If they use more, Omni gets slower.

### Tested on

So far, Omni was tested on one PC:

| | |
|---|---|
| Card | NVIDIA RTX 3060 Ti, 8 GB, driver 580, limited to 140 W |
| Link to the card | PCIe 4.0 x16 |
| CPU | Intel Core i7-11700, 8 cores |
| RAM | 32 GB DDR4-3200, two sticks |
| Disk | 512 GB NVMe SSD |
| System | Ubuntu 26.04 LTS, no screen connected |

The installer was also tested on a clean Ubuntu 22.04.

### Windows

Windows x64 support is experimental. [Build Omni from source](docs/installation.md#windows) and run the executable directly from PowerShell. The installer below is for Linux.

## Install

```sh
curl -fsSL https://github.com/Rekabytes-Enterprise/omni-rs/releases/latest/download/install.sh | sh
omni setup
omni start
```

`omni setup` checks the PC, asks which model you want, downloads it and tests it: Qwen4-35B-A3B (35 GB), Inkling 2 Mini (18 GB) or both. It can also limit the card's power, and add Omni to Pi and OpenCode. Any other app that speaks the OpenAI API can use `http://localhost:8090/v1`.

[docs/installation.md](docs/installation.md) has all commands, how to update, how to let other devices in, and how to build Omni yourself.

## Limits

- Published benchmarks were run on [one Linux PC](#tested-on)
- One request at a time; others wait
- PNG and JPEG pictures only, no video. A picture larger than about full HD is made smaller first
- With Qwen4, `temperature` stops at 0.7, because higher values mixed other languages into the text

## More

- [Installation](docs/installation.md): every step and command
- [Server](docs/server.md): the options, several models, pictures, and how chats are kept
- [Benchmark](docs/benchmark.md): the coding tests, speeds, scores and what failed
- [What we learned](docs/findings.md): the measurements, and the ideas that didn't work
- [Roadmap](docs/roadmap.md): where we want to take Omni
- [Contributing](CONTRIBUTING.md): how to report a problem or send a change

## Thanks

Thank you to everyone who tested Omni and told us how it went:

1. [yuzdaboyz](https://github.com/yuzdaboyz), who got it running on Windows

[All testers and their results](docs/testers.md)

## License

Omni is open source under the [MIT license](LICENSE). The models have their own license, Apache 2.0.

| | |
|---|---|
| Copyright | © 2026 Rekabytes Enterprise |
| Registration (SSM) | 202503277241 (IP0614333-M) |
| Business | Registered in Malaysia under the Registration of Businesses Act 1956 |
| Contact | [rekabytes.dev@gmail.com](mailto:rekabytes.dev@gmail.com) |
