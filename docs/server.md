# Server (`omni serve`)

`omni start` runs `omni serve` with options that fit your PC. Use `omni serve` yourself to choose them, or to use several models. It speaks the OpenAI chat API:

- `POST /v1/chat/completions` (also `/chat/completions`), with streaming, tool calls, pictures and `reasoning_content`
- `GET /v1/models`

```sh
omni serve qwen4-35b=PATH/TO/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --port 8090 --gpu --threads 4 --vram-gb 8.2 --kv8 --ctx 131072 \
  --mtp --mtp-depth 2 --stream-gb 8 --park-gb 2 \
  --images PATH/TO/mmproj-Qwen4-35B-A3B-Q8_0.gguf
```

These are the options for an 8 GB card and 32 GB of RAM. `omni setup` downloads the [files](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).

## Options

| Option | What it does |
|---|---|
| `NAME=PATH` | A model and the name that apps use for it. Give the first part of a model in parts |
| `--port` (default 8080) | The port |
| `--host` | The address to listen on. `127.0.0.1` lets only this PC connect |
| `--api-key` | A key that apps must send |
| `--gpu`, `--vram-gb` | Use the card, and this much of its memory |
| `--ctx 131072` | The longest chat, in tokens. A shorter one leaves room for more experts on the card |
| `--kv8` | Keep the chat's memory in 8 bits, which takes half the space |
| `--mtp`, `--mtp-depth 2` | Guess up to two tokens ahead. Qwen4 needs the file `mtp-*.gguf` in the model's folder, Inkling `mtp.safetensors` |
| `--stream-gb` | RAM from which the card can copy experts by itself |
| `--chats`, `--park-gb` | How many chats to keep, and the RAM for the ones that wait |
| `--threads`, `--cpus` | CPU threads, and the CPUs they may use |
| `--think` | Think before answering, unless the request says otherwise |
| `--images` | Read pictures, with this file. With both models, give it twice: each has its own file |

`omni serve --help` lists all of them.

Omni also copies ahead, with Qwen4 only when `--mtp` is given: when an answer repeats 12 tokens of the chat, it guesses that the copy goes on, up to 63 tokens at a time. `--lookup 0` turns that off. Chats saved without `--mtp` can't be loaded with it; the server deletes them.

## Several models

Give each model a name, and list them all:

```sh
omni serve qwen4-35b=PATH/TO/FIRST.gguf my-model=PATH/TO/SECOND.gguf --port 8090 ...
```

The first one loads at the start. After that, the `model` name in each request picks the model. Only one is in memory at a time, so switching between two 33 GB models takes about 25 seconds. Each model needs its own folder, with its own file for guessing.

## Pictures

Apps send pictures the way the OpenAI API does it, as an `image_url` with a `data:image/png;base64,...` address. PNG and JPEG work; the server doesn't fetch web addresses.

| | Qwen4 | Inkling 2 Mini |
|---|---|---|
| A token covers | 32 x 32 pixels | 40 x 40 pixels |
| Size of a picture | 64 to 2,048 tokens | 1 to 2,048 tokens |
| A full HD screenshot | 2,040 tokens | 1,296 tokens |

Larger pictures are shrunk. Qwen4 reads a full HD screenshot in about 8 seconds. Questions after that don't read it again.

One `mmproj-*.gguf` file serves all Qwen4 models given, and another one all Inkling models. The weights in it stay out of the card's memory: each layer is copied to the card just before its use. The chat's text holds a hash of each picture, so a chat only goes on from a kept one that has the same pictures. A broken picture gets a 400.

## Run it as a service

`deploy/omni-serve.service` is an example for systemd, with a limit of 19 GB of RAM. It uses the folders of the installer. If you put Omni or the model somewhere else, change the paths in it first.

```sh
cp deploy/omni-serve.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now omni-serve
sudo loginctl enable-linger $USER   # also run when nobody is logged in
```

After an update, `systemctl --user restart omni-serve` loads the new program.

## How it works

- **One model in memory.** A request for another model unloads the current one (GPU
  memory, pinned buffers and the file's RAM pages) and then loads the
  requested one, so memory use stays that of a single model. The
  conversation is read again on the new model. If the new model fails to load, the request gets the error
  and the previous model loads again. A name the server doesn't have gets a 404 `model_not_found`.
- **Model list for discovery.** `/v1/models` gives each model's
  `context_length`, `supported_parameters` (`tools`, `reasoning`, ...) and
  `architecture.input_modalities` (`text`, and `image` with `--images`), the fields OpenRouter's list uses.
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
  be cut back, so the server copies it to RAM on the way: every 4,096 tokens of
  a prompt, at its end, and before each new message (at least 512 tokens
  apart, 66 MB each). A prompt that is the same up to a save point goes on from
  there, for example with an edited message or another question about the same
  text. The chat it came from is kept too. When the client stops an answer, the
  chat goes back to the save point before it. A chat keeps up to 8, closer
  together near its end. They count towards `--park-gb` and aren't saved to
  disk, so when the server starts again a kept chat can only be continued.
- **Saved tool block.** With tools, the prompt starts with the tool list and
  its rules, the same in every chat of a harness. The first chat reads it and
  saves the state at its end; later new chats with the same tools start from a
  copy and only read the rest (the harness's own system text and messages).
  It's kept in RAM per loaded model and read again after a model swap or when
  the server starts again.
- **Progress in the log.** Long reads log a line every 4,096
  tokens, so a long read shows it's moving.
- **Reads finish even if the client leaves.** A harness that times out during
  a long read drops the connection, but
  the read goes on to the end and the chat is kept. The retry sends the same
  prompt, so it starts answering at once.
- **Chats saved to disk.** After 15 s without requests, and before a model
  swap, changed chats, the saved tool block and the answer texts are written
  to `<model>.chats/` next to the model file (each file written under a
  temporary name, then renamed). When the model loads, the newest `--chats` of
  them are loaded, so chats survive a swap or a new start. A file saved for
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
  `reasoning_effort` other than `none`. Qwen4 has three levels, `low`, `high` and `xhigh`. Inkling also has `minimal` and
  `medium`, and thinks a little even with `none`. Both use `high` when the request names none.
- **Limits.** When the request doesn't say, an answer can have 32,768 tokens. Thinking gets half of an answer's limit, and
  16,384 tokens at most. Then the answer starts.
- **Sampling.** At `temperature` 0 the most likely token is taken every time.
  Above 0 it's drawn from the likeliest tokens that make up 95% together. Without
  a `temperature`, Qwen4 uses 0 and Inkling uses 1, as its maker set it. For
  Qwen4, values from 0.7 to 2 count as 0.7, because higher ones mix other
  languages into the text. Inkling's highest is 1. `top_p` is ignored.
- While a model loads, a long prompt is read or a tool call is written, the stream
  sends SSE comments (`: loading the model`, `: reading prompt 512/4000`,
  `: writing a tool call`) to keep the connection alive.
