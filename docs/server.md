# Server (`omni serve`)

`omni serve` speaks the OpenAI chat API, so harnesses such as Hibiscus can
use the model:

- `POST /v1/chat/completions` (also `/chat/completions`), with streaming,
  tool calls, pictures and `reasoning_content`
- `GET /v1/models`

```sh
./target/release/omni serve \
  qwen4-35b=$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --port 8090 --think --gpu --threads 4 --cpus 6,7,14,15 \
  --vram-gb 8.2 --kv8 --ctx 131072 --park-gb 2 \
  --mtp --mtp-depth 2 --stream-gb 8
```

For a model split into parts, give the first part. With a single model, the path alone is enough (plus `--name` to set
its name). With Qwen4, `--mtp` needs the file `mtp-*.gguf` in the model's folder. It then
also copies ahead: when an answer repeats 12 tokens of the chat, it guesses that the copy goes on (`--lookup 0` turns
that off). Chats saved without `--mtp` can't be loaded with it; the server deletes them.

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
  about 25 s between two Qwen4-35B files, and the conversation is read again
  on the new model. If the new model fails to load, the request gets the error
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
- **Pictures (Qwen4, `--images FILE`).** `FILE` is the model's `mmproj-*.gguf`, and one file serves all
  models given. A message can hold `image_url` parts with a PNG or JPEG as a `data:` URL; the server doesn't
  fetch web addresses. A token covers 32 x 32 pixels, and a picture gets 64 to 2,048 tokens, so larger ones
  are shrunk. The file's weights stay out of VRAM: each layer is copied to the card just before its use, and
  a full HD picture takes 240 MB there for 4 s. The chat's text holds a hash of each picture, so a chat only
  goes on from a kept one that has the same pictures. A broken picture gets a 400.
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

Measured on rkb with an older 35B model, `--mtp --stream-gb 4`: 37.3 tokens/s warm on a 500-token
answer, the same as `generate`. A tool-call round trip where the client sent
the answer back without its reasoning reused 397 of 447 prompt tokens.
