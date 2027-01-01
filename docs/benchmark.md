# Benchmark

A 35B model on an 8 GB card worked on a real coding job for 76 minutes, and the engine didn't fail once. Everything here was measured on one PC on 30 December 2026: RTX 3060 Ti with 8 GB, limited to 140 W and 1,600 MHz, i7-11700, 32 GB RAM. The model is Qwen4-35B-A3B in Q4_K_M. [Part 4](#4-inkling-2-mini) has the results of the second model, Inkling 2 Mini, from 1 January 2027 on the same PC.

![A 35B model coding for 76 minutes on an 8 GB card: no failed requests out of 180, 62 tokens per second, a longest chat of 115K tokens, 98% of the chat remembered](images/bench-engine.png)

A coding tool sends the whole chat again with every step. Over 180 requests, that came to 11.5 million tokens. Omni kept its notes on the chat and read only the 2% that was new, which took 4 minutes. Reading all of it each time would have taken about 2.7 hours at 1,190 tokens/s.

## What this benchmark is about

It answers two questions. Can a home PC with an 8 GB card run a 35B model through a long coding job? And is the AI's work any good?

It doesn't compare Omni with other engines. The only models we tested are the two that Omni runs.

## How to read the scores

A score is how many answers were right, out of all the questions. 112 of 114 means there were 114 tests, and the AI's work passed 112 of them. It doesn't mean that Omni beat 112 others.

A percentage says the same thing in another way. 152 of 164 is 93%, so the AI got 93% of those tasks right, and 100% would be all of them. It isn't how much of the job was finished, or how fast it ran.

Each answer is either right or wrong. One that is almost right counts as wrong.

## Who does what

| | Its job | What shows it here |
|---|---|---|
| Omni, the engine | Runs the model on the card | Speed, long chats, no failed requests |
| Qwen4, the model | Thinks and writes the code | Most of the test scores |
| [Pi](https://pi.dev), the coding tool | Opens files, runs commands, shortens long chats | 185 tool calls |

Omni doesn't make the model smarter. But if it calculated something wrong or broke the tool calls, the code would get worse. Good scores show that all three work together.

## 1. Building a SQL database

The Pi coding tool, version 1.12.0, got an empty folder and one request: build a small SQL database in Python, with the same results as SQLite. When that part ended, a second request added harder features to the same code. Nobody helped in between. Thinking was on medium, and each part had a limit of 50 minutes.

### Why a SQL database

It's a hard test for the engine, and the answers can be checked exactly.

- It's long. The job took 180 requests, and the chat grew to 115K tokens twice. Short questions don't test long chats, or whether the engine keeps its notes from one step to the next.
- Small mistakes show. The parts depend on each other, so a wrong calculation or a broken tool call in the engine could spoil the code.
- The score isn't an opinion. The same SQL runs in SQLite, and the results match or they don't.
- It can grow. Part 2 adds features to the same code and shows whether the old parts still work.

### Results

![Hidden tests passed: 98%, 112 of 114, for the database, then 93%, 38 of 41, for the new features. 100% means every test gave the same answer as SQLite](images/bench-build.png)

| | Part 1: build it | Part 2: add features |
|---|---:|---:|
| Hidden tests passed | 112 of 114 (98%) | 38 of 41 (93%) |
| Time | 50 min (stopped by the limit) | 26 min |
| Tokens written | 178,132 | 90,044 |
| Writing speed | 62 tokens/s | 62 tokens/s |
| Tool calls | 94 | 91 |
| Edits that Pi refused | 0 | 3 |
| Times Pi shortened the chat | 1 | 1 |

The finished database is 3,500 lines of Python. After part 2, it still passed the same 112 tests from part 1.

### How it was scored

The AI never saw the 155 tests. Each one runs the same SQL in the new database and in SQLite 3.46.1, and counts only if both give the same answer.

### What it got wrong

| Area | What fails |
|---|---|
| Limits | `LIMIT -1`, which means no limit in SQLite |
| Groups | `GROUP BY` with a column's new name |
| `WITH RECURSIVE` | With `UNION`, it doesn't stop when rows repeat |
| `WITH` | Using it inside `IN (...)` |
| Window functions | Using them together with `GROUP BY` |

All five give an error, not a wrong answer. At the end of part 2, the AI said everything worked, and its own 70 tests passed. They didn't cover these cases.

## 2. 356 short questions

These run without thinking, one try each.

![Right answers: code 93%, maths 99%, tool calls 90%, facts in long texts 100%, staying in one language 90%. 100% means every answer was right](images/bench-questions.png)

| Test | What counts as right | Right | Score |
|---|---|---:|---:|
| Code: [HumanEval](https://github.com/openai/human-eval) | The function it wrote passes all the checks that come with the task | 152 of 164 | 93% |
| Maths: the first 150 of [GSM8K](https://github.com/openai/grade-school-math) | The final number is the correct one | 148 of 150 | 99% |
| Tool calls | It picks the right tool, such as "read a file", and gives it the right details | 18 of 20 | 90% |
| Finding facts in long texts | It finds all five facts hidden in the text | 2 of 2 | 100% |
| Staying in one language | No letters from other alphabets, no word written twice in a row, and not cut short | 18 of 20 | 90% |

To run them again, start the server on port 8090 and use `eval/bench.py run LABEL`.

## 3. Speed and long texts

The speed depends on what the model writes, so compare only numbers from the same row.

| | Result |
|---|---:|
| Writing, five short prompts | about 55 tokens/s |
| Writing code, short chat | 63 tokens/s |
| Writing code after 115,000 tokens | 55 tokens/s |
| Rewriting a whole file | about 135 tokens/s |
| Reading a 30,400-token text | 1,190 tokens/s |
| Reading a 130,381-token text | 1,124 tokens/s |
| Hidden facts found in that text | 5 of 5 |
| Eight coding tasks solved, with thinking | 8 of 8 |
| Eight coding tasks solved, without thinking | 7 of 8 |

## 4. Inkling 2 Mini

Inkling got the same two requests as Qwen4 in [part 1](#1-building-a-sql-database), with the same tools, tests and limit of 50 minutes each. The model is Inkling 2 Mini in UD-Q4_K_M.

| | Qwen4-35B-A3B | Inkling 2 Mini |
|---|---:|---:|
| Thinking level | medium | low |
| Part 1, hidden tests passed | 112 of 114 (98%) | 100 of 114 (88%) |
| Part 2, hidden tests passed | 38 of 41 (93%) | 25 of 41 (61%) |
| Time for part 1 | 50 min (stopped by the limit) | 50 min (stopped by the limit) |
| Time for part 2 | 26 min | 50 min (stopped by the limit) |
| Tokens written, both parts | 268,176 | 155,760 |
| Writing speed | 62 tokens/s | 36 tokens/s |
| Tool calls | 185 | 86 |

Omni ran both parts without an engine error. The longest chat had 114,377 tokens. After part 2, the database still passed the same 100 tests from part 1.

### What Inkling got wrong

| Area | What fails |
|---|---|
| `INTERSECT` and `EXCEPT` | All 4 tests. It had started on them, but they give an error |
| `WITH RECURSIVE` | Its code never stopped. It spent about the last 23 minutes of part 2 on this |
| `ALTER TABLE` | `ADD COLUMN` in 3 of 8 tests |
| Changing rows | 6 of 20 tests, such as an `UPDATE` that changes the row's id |
| `UNION` | It keeps some rows that repeat |
| Limits | `LIMIT -1`, which means no limit in SQLite |

Most of these give an error. Some give a wrong answer, such as `UNION` and `LIMIT -1`.

Inkling didn't do the short questions in part 2 of this page, or the speed tests in part 3.

## 5. Part 3: reading pictures

This part is ready, but no model has done it yet, so there are no results here.

It has 20 pictures and 40 questions, two for each picture. We drew the pictures ourselves, so every question has one right answer.

| Kind | Pictures |
|---|---|
| Screens | A failing test in a terminal, code in an editor, a phone's settings, a receipt |
| Charts | Bars, lines, a pie, sideways bars without numbers |
| Tables | A staff list, a calendar, a bus timetable, a spreadsheet |
| Drawings | A flowchart, database tables, a folder tree, a train map |
| Pages and shapes | A sign-up page, a dashboard, colored shapes, a clock |

An answer counts only if it's the right one and nothing else. Capital letters and a full stop at the end don't matter. The model answers without thinking, or with as little as it can, at temperature 0. There are no photos in it, so it doesn't show how well a model understands those.

To run it on any model that the server has, start the server with `omni start` and give the model's name:

```sh
eval/bench.py run LABEL pictures --model inkling-2-mini
```

The answers go to `eval/results/LABEL.json`. To compare two models, run both and use `eval/bench.py compare LABEL1 LABEL2`.

## What these numbers can't tell you

- Each part of the database test ran once. Another run could score differently.
- The AI compared its work with the real SQLite while testing. The database itself doesn't use it, but this probably helped the score.
- It's one kind of program, in Python and with no screens. It says little about websites or other languages.
- HumanEval and GSM8K are public, so the model may have seen some of the questions in training.
- Inkling thought on a lower level than Qwen4, so the two columns in part 4 aren't only about the models.
- Other engines and models weren't tested.
