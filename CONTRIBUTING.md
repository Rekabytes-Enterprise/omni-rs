# Contributing

Thanks for helping. Every change starts with an issue, so that nobody does work that can't be used.

## The steps

1. **Open an issue.** Say what is wrong, or what you want to add. If there is an issue already, use that one.
2. **Ask for it.** Write in the issue that you want to work on it. Wait until it's assigned to you.
3. **Make a branch.** Fork the repo and start from `main`. Name the branch after the change, such as `fix/long-chats`.
4. **Open a pull request to `main`.** GitHub fills in a template. Keep the line `Closes #12` with your issue's number, and the issue closes by itself when the change is merged.
5. **Wait for the review.** The checks must pass, and the owner reads every change before it's merged.

Keep a pull request to one change. Small ones are reviewed sooner.

## Build and test

```sh
cargo build --release --features cuda
cargo test --release                   # needs no card
cargo test --release --features cuda   # needs an NVIDIA card with free memory
```

GitHub runs the build and the tests that need no card. It has no card, so if you change something in `src/cuda`, run the last line yourself and put the result in the pull request.

For a change that should be faster, give the speed before and after on the same prompt, and say which card you used.

## One place for each fact

A number that is written in two places will be wrong in one of them later.

| What | Where |
|---|---|
| Values that several parts of the code share, or that the docs mention | `src/settings.rs` |
| Values that one part uses | A named constant in that file |
| Measured speeds and scores | `docs/benchmark.md` |
| What we tried and learned | `docs/findings.md` |
| Install steps and commands | `docs/installation.md` |
| Server options | `docs/server.md` |

- Use the constant in the code. Don't write its number again in a comment or a message.
- Don't put measured speeds in comments. They change with every version.
- Change a value in `src/settings.rs`, then run `cargo test --release --test docs`. It lists each sentence in the docs that still has the old value.

## Style

- Comments say why, in plain words. Leave them out when the code already says it.
- Commit messages look like `feat(server): keep eight save points`. The other types are `fix`, `docs` and `test`.
- Don't copy code from other engines. Omni's code is its own.

Your changes get the same [license](LICENSE) as Omni.
