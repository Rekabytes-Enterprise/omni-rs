# Installation

This page has every step from an empty PC to a running model, and the commands you need later. [server.md](server.md) has the options of the server itself.

## What you need

The [README](../README.md#what-you-need) has the PC we tested, and what to know about Windows. Omni was tested on Ubuntu 26.04, and the installer also on Ubuntu 22.04.

## Install

For Windows, skip to [the Windows build instructions](#windows).

```sh
curl -fsSL https://github.com/Rekabytes-Enterprise/omni-rs/releases/latest/download/install.sh | sh
omni setup
omni start
```

1. The first line installs Omni for your user, without `sudo`. It also downloads one library from NVIDIA.
2. `omni setup` checks the PC, asks which model you want, downloads it and tests it. It asks before it downloads or changes anything. If the download stops, run it again and it goes on from the same place.
3. `omni start` starts the server. It's ready when it prints its address. Stop it with Ctrl+C.

If the terminal can't find `omni`, open a new one.

### Where everything is

Omni keeps everything in one folder, `~/.omni`, in your own home folder:

| Folder or file | What it holds |
|---|---|
| `~/.omni/bin` | The program |
| `~/.omni/lib` | NVIDIA's library |
| `~/.omni/models` | The models |
| `~/.omni/config.json` | Your settings |

The only thing outside it is a small link, `~/.local/bin/omni`, so that you can type `omni`.

## Commands

| Command | What it does |
|---|---|
| `omni setup` | Checks the PC, downloads a model and tests it. Run it again to add the other one |
| `omni setup --model inkling` | Installs Inkling 2 Mini without asking. The others are `qwen4` and `both` |
| `omni setup --dir FOLDER` | The same, with the model in another folder |
| `omni setup --yes` | Says yes to every question, and installs Qwen4 unless `--model` says otherwise. It leaves the card's power as it is |
| `omni start` | Starts the server with options that fit the PC |
| `omni start --port 9000` | Uses another port. The default is 8090 |
| `omni protect` | Limits the card's power |
| `omni protect --watts 150` | Limits it to 150 W |
| `omni protect --off` | Removes the limit |
| `omni --version` | Shows the version |
| `omni --help` | Lists all commands. `omni start --help` explains one |

## Use it in your apps

`omni setup` offers to add Omni to Pi and OpenCode. In other apps that speak the OpenAI API, use these settings:

| Setting | Value |
|---|---|
| Address | `http://localhost:8090/v1` |
| Model | `qwen4-35b` or `inkling-2-mini` |
| API key | anything, unless you set one |

To test it from a terminal:

```sh
curl http://localhost:8090/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Choose a model

| Model | Name in your app | Download | Pictures |
|---|---|---|---|
| Qwen4-35B-A3B | `qwen4-35b` | 35 GB | yes |
| Inkling 2 Mini | `inkling-2-mini` | 18 GB | yes |

In our coding test, Qwen4 was faster and passed more of the tests. [benchmark.md](benchmark.md#4-inkling-2-mini) compares them.

With both installed, pick one in your app by its name. `omni start` serves both on the same address and loads Qwen4 first. When a request names the other one, Omni changes to it, which takes up to half a minute. Each model keeps its own chats.

### From other devices

Only your own PC can connect at first. To let other devices in, set a key:

```sh
omni start --host 0.0.0.0 --api-key YOUR_KEY
```

They use `http://YOUR_PC_ADDRESS:8090/v1` and the same key. The connection isn't encrypted, so only do this on a network you trust.

## Protect the card

Omni can keep the card busy for hours. The card it was made on, an RTX 3060 Ti, shut off under that load until its power was limited.

`omni setup` asks whether to set a limit, and `omni protect` sets it later. It limits the card to 70% of its normal power and lowers its highest clock. That's 140 W and 1,600 MHz on an RTX 3060 Ti. The limit is set again each time the PC starts. It needs `sudo` and a Linux with systemd.

`omni setup` also shows the card's PCIe link, and tells you if the card and the PC could use a faster one.

## Update

Run the install line again, then stop Omni and start it again. The model stays.

To install one version, add it at the end:

```sh
curl -fsSL https://github.com/Rekabytes-Enterprise/omni-rs/releases/latest/download/install.sh | sh -s -- v0.2.2
```

Each version is on the [releases page](https://github.com/Rekabytes-Enterprise/omni-rs/releases).

## Remove it

If you limited the card, run `omni protect --off` first. This then deletes Omni, its settings and the model:

```sh
rm -r ~/.omni ~/.local/bin/omni
```

If you chose another folder for the model, delete that folder too.

## Build it yourself

You need Rust and the NVIDIA driver. The program also needs NVIDIA's NVRTC library when it runs, which comes with the CUDA toolkit.

```sh
git clone https://github.com/Rekabytes-Enterprise/omni-rs
cd omni-rs
cargo build --release --features cuda
./target/release/omni setup
```

### Windows

Install Rust with the x64 MSVC toolchain, Visual Studio Build Tools with Desktop development with C++, Git, the NVIDIA driver and the CUDA toolkit. Make sure the toolkit's NVRTC DLLs are on your PATH. From PowerShell:

```powershell
git clone https://github.com/Rekabytes-Enterprise/omni-rs
cd omni-rs
cargo build --release --locked --features cuda
.\target\release\omni.exe --version
```

Download a supported GGUF model separately. Replace the example path with the first shard and keep the other shards in the same directory.

```powershell
.\target\release\omni.exe generate "C:\models\model.gguf" --gpu --prompt "Hello" --max-tokens 32
.\target\release\omni.exe serve "C:\models\model.gguf" --gpu --host 127.0.0.1 --port 8090
```

Run these commands directly without WSL. The Linux installer, systemd service and power protection instructions do not apply. If you use `--cpus`, choose logical CPUs from one Windows processor group.

## Problems

| Message or problem | What to do |
|---|---|
| `No working NVIDIA card found` | Run `nvidia-smi`. If that fails too, install the NVIDIA driver |
| `Omni needs 550 or newer` | Update the NVIDIA driver |
| `The download stopped` | Run `omni setup` again |
| `The model isn't installed yet` | Run `omni setup` |
| `Address already in use` | Another program has it. Use `omni start --port 9000`, and the same port in your apps |
| It's much slower than the benchmark | Close other programs that use the card or a lot of RAM. The first answers after a start are slower too |

For anything else, open an [issue](https://github.com/Rekabytes-Enterprise/omni-rs/issues) with the message and the output of `nvidia-smi`.
