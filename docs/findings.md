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

That comparison rounds the model's most precise parts and the chat's memory to 8 bits on both sides, as Omni does. Against the model without any rounding, that rounding alone changed 26 of 513 next tokens in a code sample. It predicted the code equally well: perplexity 5.556, against 5.557.

## 6. A broken number can hide a bug

When a score was "not a number", the program that picks experts skipped its work, and the next one read from a stray address. Such scores now rank last, and a test covers it.

## 7. A list of tools makes the model sensitive

Coding apps send a list of tools, and the model answers with calls in a fixed format. Some calls started in the wrong format, so the app got text instead of an action. After a tool list, changing the input by 0.1% moved even the exact model's scores a lot, and our rounding is about that size.

More exact maths would only make this rarer. Now, once the model starts a call, Omni makes it follow the format.

![Broken tool calls: 14 of 96 before, 0 of 192 after](images/tool-calls.png)

## 8. Thinking needs a limit

We asked for a lift simulator in one HTML file and scored it with 10 logic checks. On two tries the model was still thinking after 60,000 tokens and 15 minutes, and gave no page. Omni now lets it think for half of the answer's limit, up to 16,384 tokens. Then the answer starts.

![Tokens for the same task: 60,000 and no answer before, about 21,000 and 9 out of 10 after](images/thinking-limit.png)

Without thinking the page scored 2 to 7. Medium and max scored 8 or 9 whenever they finished. This was one task with few tries, so it's a rough guide.

![Lift test scores for each thinking level](images/thinking-levels.png)

If a request doesn't set a limit, an answer can now have 32,768 tokens. The old 4,096 would have cut off all but two of these answers. A full 32K answer took 10 minutes at 54 tokens/s.

## 9. Long chats write 12% slower

We first compared 58 tokens/s in a short chat with 43 in a long one, but those were different texts. On the same coding tasks, Omni writes 63 tokens/s in a short chat and 55 after 115K tokens.

![Writing speed for the same coding tasks: 63 tokens per second in a short chat, 55 after 115K tokens](images/long-chats.png)

We also timed each part while the same text was written after 32K and after 120K tokens. A pass of three tokens took 4.2 ms longer, 43.3 ms in all. Experts took 2.8 ms of that, because fewer of them fit on the card. Finding the right parts of the long text took most of the rest.

## 10. Copying is twice as fast

When a model rewrites a file, most of the text is already in the chat. Once 12 tokens in a row match an earlier place, Omni guesses that the copy goes on, up to 63 tokens at a time. The model still checks every token.

![Rewriting a whole file: 72 tokens per second before, 135 with copying ahead, 125 after a 115K-token chat](images/copy-ahead.png)

Four rewritten files came out word for word the same with and without it. New code and small edits don't get faster. The coding benchmark stayed at 152 of 164.

## What's next

Two ideas for faster long chats. Neither is built, and the gains are estimates.

| Idea | Why it could help | Risk |
|---|---|---|
| Keep the chat's memory in RAM | About 4 tokens/s at 128K, at most | More to copy for each token |
| Store half of the chat's memory in 4 bits | About 4 more experts per layer at 128K | Quality on long texts isn't known |

[roadmap.md](roadmap.md) has the larger goals.

## References

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), the model, and Qwen's code for it in Hugging Face transformers. Omni's maths is checked against that code.
- [Magnitude](https://github.com/magnitudedev/magnitude) (Apache 2.0), a larger engine for many models and devices. We read its source to plan the 128K design. Omni shares several of its ideas, among them splitting missed experts between card and CPU, and save points. The code is our own.
