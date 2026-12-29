# What we learned

Everything here was measured on one PC in December 2026: RTX 3060 Ti with 8 GB, limited to 140 W and 1,600 MHz, i7-11700, 32 GB RAM. Runs differ by about 5%.

## 1. Check the PCIe link first

Copies from RAM to the card ran at 7.6 GB/s. A Linux setting (the card's IOMMU group was on `DMA-FQ`) was slowing them down. With `identity` they run at 25.3 GB/s. Nothing in Omni changed, and reading got 34% faster. Our goal was 1,200 tokens per second.

![Reading speed: 569, 889, then 1,190 tokens per second](images/reading-speed.png)

## 2. Guessing ahead only paid off after another fix

A small extra block guesses the next two tokens, and the model checks them in one go. Alone, that gained nothing we could measure. Checking three tokens needs more experts, and the CPU had to compute the ones missing from the card. Once the card took a share of them, guessing helped.

![Writing speed: 38, 39, 44, then 50 tokens per second](images/writing-speed.png)

Two later changes were tested on other prompts. Letting the card pick its own experts took writing from 50.4 to 52 tokens/s, and the faster link took it to 55.

## 3. Long texts need save points

In 30 of the 40 layers the model keeps a running state that can't be wound back. Without a copy of it, one edited word means reading the whole text again. Omni saves a 66 MB copy every 4,096 tokens, which takes 28 ms.

![Wait for the first word: 34.7 s for a full read, 0.31 to 3.2 s after](images/first-word.png)

## 4. Predicting experts wasn't worth building

We tried to guess which experts the next layer needs and fetch them early. The first 8 guesses named 57% of the missing ones. In a simulation that made writing 0 to 3% faster, and perfect guesses only 2 to 5%. With a fast link, an expert can be copied at the moment it's needed.

## 5. Faster maths changed some words, not the quality

The fast programs for reading round numbers to 11 bits. The model then picks the same next token as the exact version about 97% of the time. Its predictions are as good: lower perplexity is better, and it barely moved.

| Text | Same first choice | Perplexity, exact | Perplexity, fast |
|---|---:|---:|---:|
| Prose | 925 of 943 | 3.119 | 3.106 |
| Rust code | 1,100 of 1,135 | 2.899 | 2.901 |
| Mixed | 947 of 976 | 3.460 | 3.448 |

## 6. A broken number can hide a bug

When a score was "not a number", the program that picks experts skipped its work, and the next one read from a stray address. Such scores now rank last, and a test covers it.

## What we'd try next on 8 GB

None of this is built. The gains are estimates.

| Idea | Why it could help | Risk |
|---|---|---|
| Keep the chat's memory in RAM and only its index on the card | A full 128K chat takes 1.5 GB of the card. Moving it would leave about 70 experts per layer there, instead of 53. | About 22 MB more to copy per token, 0.9 ms. Reading may get slower. |
| Store half of the chat's memory in 4 bits | About 4 more experts per layer at 128K | Quality on long texts isn't known |
| A stronger guesser | More right guesses per check | Needs a trained file that fits this model, and room on the card |

## References

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), the model, and Qwen's code for it in Hugging Face transformers. Omni's maths is checked against that code.
- [Magnitude](https://github.com/magnitudedev/magnitude) (Apache 2.0), a larger engine for many models and devices. We read its source to plan the 128K design. Omni shares several of its ideas, among them splitting missed experts between card and CPU, and save points. The code is our own.
