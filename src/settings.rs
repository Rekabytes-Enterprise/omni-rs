//! The values that several parts of Omni share, or that the docs mention. Change them here.
//!
//! The code reads them from this file. `tests/docs.rs` fails when the README or a page in docs/ says something else,
//! and names the sentence to change. A value that only one part uses stays in that part.

/// The port of `omni start`, and the one that coding tools are set up with.
pub const PORT: u16 = 8090;
/// The port of `omni serve` when none is given.
pub const SERVE_PORT: u16 = 8080;
/// The names that apps use for the models.
pub const MODEL_NAME: &str = "qwen4-35b";
pub const INKLING_NAME: &str = "inkling-2-mini";
/// Its file for guessing ahead.
pub const INKLING_MTP: &str = "mtp.safetensors";

/// The oldest NVIDIA driver with the CUDA 12.4 calls.
pub const DRIVER: u32 = 550;
/// Memory of the smallest card that works, in GB.
pub const LEAST_VRAM_GB: u32 = 6;
/// Cards with less than this get `SMALL_CARD_TEXT`.
pub const FULL_VRAM_GB: u32 = 8;
/// RAM of the smallest PC that works, in GB as it is sold.
pub const LEAST_RAM_GB: u64 = 16;
/// RAM that runs the model at full speed, in GB as it is sold.
pub const BEST_RAM_GB: u64 = 32;
/// The card's power and clock with `omni protect`, as shares of its normal ones.
pub const POWER_SHARE: f64 = 0.7;
pub const CLOCK_SHARE: f64 = 1600.0 / 2100.0;

/// Longest text, in tokens.
pub const LONGEST_TEXT: usize = 131_072;
pub const SMALL_CARD_TEXT: usize = 65_536;
/// Longest answer when the request doesn't say.
pub const LONGEST_ANSWER: usize = 32_768;
/// Most tokens to think for. Some answers never stop thinking on their own.
pub const MOST_THINKING: usize = 16_384;
/// Higher temperatures count as this one: many clients ask for 1 by default, and there the model mixes languages.
pub const MOST_TEMPERATURE: f32 = 0.7;
/// Inkling's temperature when the request doesn't say, and its highest. Its maker set it, and at 0 the model repeats
/// itself in long thinking.
pub const INKLING_TEMPERATURE: f32 = 1.0;
/// Seconds without output after which the server tells the client that it's still writing.
pub const QUIET_SECS: u64 = 5;
/// Larger pictures are shrunk to this many tokens.
pub const MOST_PICTURE_TOKENS: usize = 2048;

/// Tokens that Qwen4 reads at once. The server saves a point after each.
pub const READ_STEP: usize = 4096;
/// Save points a chat keeps.
pub const SAVE_POINTS: usize = 8;
/// Tokens from one save point to the next, at least.
pub const SAVE_POINTS_APART: usize = 512;
/// Seconds without requests after which changed chats are saved to disk.
pub const SAVE_AFTER_SECS: u64 = 15;
/// Chats kept at once, and the GB of RAM for the ones that wait.
pub const CHATS: usize = 4;
pub const PARK_GB: f64 = 3.0;

/// Tokens that must repeat before Omni guesses that a copy goes on. With fewer, new code is written slower, because
/// its short phrases repeat by chance.
pub const COPY_AFTER: usize = 12;
/// Most tokens to guess at once in a copy. With the token before them they fill a group, whose missed experts all go
/// to the GPU.
pub const MOST_COPY: usize = 63;
