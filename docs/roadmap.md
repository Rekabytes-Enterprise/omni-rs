![Omni roadmap. Our goal: strong AI at home, on the PC you already have](images/roadmap-goal.png)

# Roadmap

**Our goal: everyone can run a strong AI model at home, on the PC they already have.** No subscription, no data sent away, and no expensive graphics card.

Omni already runs a 35B model on an 8 GB card. Here is where we want to take it. There are no dates, and the order can change.

![Four goals. Any graphics card: NVIDIA today, then AMD and Intel Arc. Windows: Linux today, then Windows itself. More models: one family today, then small and huge ones. Faster: long chats already work, then as fast as short ones](images/roadmap-goals.png)

## Any graphics card

| | Now | Goal |
|---|---|---|
| NVIDIA | Works, tested on one card | Tested on many, from 6 GB to 24 GB and more |
| AMD | Not yet | The same models, at a good speed |
| Intel Arc | Not yet | The same models, at a good speed |

Omni's programs for the card are written for NVIDIA. AMD and Intel each need their own version, so this is the biggest job on the list.

## Windows

Omni should run on Windows itself, with an installer as simple as the one for Linux.

## More models

![A model for every PC. Old PC: smaller models, a goal. 8 GB card: a 35B model, works today. 24 GB card: far larger models, a goal](images/roadmap-models.png)

- **More families.** Omni runs Qwen4 and Inkling 2 Mini today. We want people to choose from several, and to install one with a single command.
- **Bigger models for bigger cards.** Omni splits a model between the card, the RAM and the SSD. The same idea should let a 24 GB card run models far larger than 35B.
- **Smaller models for smaller PCs.** A laptop or an old PC should have a good choice too.

## Faster, on the same PC

Long chats already work, and Omni reads only what is new in them. We want them to write as fast as short ones, and we want PCs with 16 GB of RAM to be fast enough for daily work.

## Done

- **0.2.2:** part 3 of the benchmark, for reading pictures, which runs on any model.
- **0.2.1:** Inkling's benchmark results in the docs.
- **0.2.0:** Inkling 2 Mini as a second model, which also reads pictures, and a fix for a crash in long chats.
- **0.1.3:** everything of Omni is now in one folder, `~/.omni`.
- **0.1.2:** the new roadmap and tidier docs.
- **0.1.1:** a power limit for the card, an install guide and automatic checks for pull requests.
- **0.1.0:** Qwen4-35B-A3B on an 8 GB card, with long chats, tool calls, thinking levels, pictures, several models on one port, and an installer.

## Help us get there

The easiest way to help is to run Omni on your card and tell us how it went, good or bad. If you know AMD, Intel or Windows, we'd love your help. [CONTRIBUTING.md](../CONTRIBUTING.md) has the steps.
