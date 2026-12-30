# Roadmap

What we want to do next, in no fixed order and without dates. To work on something here, open an issue first: [CONTRIBUTING.md](../CONTRIBUTING.md) has the steps.

## Run on more PCs

- **More NVIDIA cards.** Omni was tested on one card, the RTX 3060 Ti. Results from other cards are welcome, good or bad.
- **Windows, through WSL 2.** Nobody has tried it yet. The open question is whether the card may still copy experts from RAM by itself, because WSL limits that kind of memory.

## Faster long chats

These are ideas, and the gains are estimates.

| Idea | Why it could help | Risk |
|---|---|---|
| Keep the chat's memory in RAM | About 4 tokens/s at 128K, at most | More to copy for each token |
| Store half of the chat's memory in 4 bits | About 4 more experts per layer at 128K | Quality on long texts isn't known |

## Done

- **0.1.1:** a power limit for the card, an install guide and automatic checks for pull requests.
- **0.1.0:** Qwen4-35B-A3B on an 8 GB card, texts up to 131,072 tokens, tool calls, thinking levels, pictures, several models on one port, and an installer.

[findings.md](findings.md) has what we tried on the way, and the ideas that didn't work.
