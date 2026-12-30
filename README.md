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

`omni setup` downloads the file this needs. [docs/server.md](docs/server.md#pictures) shows how apps send a picture.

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

## What you need

| | Minimum | Best |
|---|---|---|
| System | 64-bit Linux | 64-bit Linux |
| Card | NVIDIA with 6 GB, driver 550 | NVIDIA with 8 GB or more |
| RAM | 16 GB, with 12 GB free | 32 GB, with 19 GB free |
| Free space | 40 GB, on an SSD | 40 GB, on a fast NVMe SSD |

The RAM that other programs leave free decides the speed. A desktop with a browser can take 8 GB:

| RAM in the PC | Other programs use | Left for Omni | Writing code |
|---|---|---|---:|
| 32 GB | up to 12 GB | 19 GB | about 70 tokens/s |
| 16 GB | 4 GB, a server without a screen | 12 GB | 20 to 32 tokens/s |
| 16 GB | 8 GB, a desktop | 8 GB | about 15 tokens/s |

On the PC you work on, use 32 GB. With 16 GB, Omni fits better on a spare PC that does nothing else.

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

**Not tested yet.** Omni doesn't run on Windows itself. WSL 2, which runs Linux inside Windows, may work. You'd need 32 GB of RAM, because Windows alone can use 7 to 8 GB. WSL gets only half of the RAM unless you raise its limit, so set `memory=20GB` in `.wslconfig`.

## Install

```sh
curl -fsSL https://github.com/Rekabytes-Enterprise/omni-rs/releases/latest/download/install.sh | sh
omni setup
omni start
```

`omni setup` checks the PC, downloads the model (35 GB) and tests it. It can also limit the card's power, and add Omni to Pi and OpenCode. Any other app that speaks the OpenAI API can use `http://localhost:8090/v1`.

[docs/installation.md](docs/installation.md) has all commands, how to update, how to let other devices in, and how to build Omni yourself.

## Limits

- Tested on [one PC](#tested-on), and on Linux only
- One request at a time; others wait
- PNG and JPEG pictures only, no video. A picture larger than about full HD is made smaller first
- `temperature` stops at 0.7, because higher values mixed other languages into the text

## More

- [Installation](docs/installation.md): every step and command
- [Server](docs/server.md): the options, several models, pictures, and how chats are kept
- [Benchmark](docs/benchmark.md): the coding tests, speeds, scores and what failed
- [What we learned](docs/findings.md): the measurements, and the ideas that didn't work
- [Roadmap](docs/roadmap.md): what we want to do next
- [docs/older-models.md](docs/older-models.md): the older models this engine started with
- [Contributing](CONTRIBUTING.md): how to report a problem or send a change

## License

Omni is free to use, change and share under the [MIT license with the Commons Clause](LICENSE). **You may not sell it.** That includes a paid product or paid hosting that is mostly Omni. The model has its own license, Apache 2.0.
