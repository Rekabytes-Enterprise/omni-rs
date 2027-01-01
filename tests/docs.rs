//! Fails when the docs say something else than `src/settings.rs`, or when a measured speed is in a comment.

use std::path::Path;

use omni::settings::*;

fn read(path: &str) -> String {
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
    // A sentence may go on in the next line.
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// 131072 as 131,072.
fn commas(n: usize) -> String {
    let s = n.to_string();
    let parts: Vec<&str> = s.as_bytes().rchunks(3).rev().map(|c| std::str::from_utf8(c).unwrap()).collect();
    parts.join(",")
}

#[test]
fn docs_match_the_settings() {
    let needs = [
        ("README.md", format!("NVIDIA with {FULL_VRAM_GB} GB, driver")),
        ("README.md", format!("| RAM | {BEST_RAM_GB} GB, with 19 GB free")),
        ("README.md", format!("http://localhost:{PORT}/v1")),
        ("docs/installation.md", format!("http://localhost:{PORT}/v1")),
    ];
    let (install, server) = ("docs/installation.md", "docs/server.md");
    let mut expected: Vec<(&str, String)> = needs.into();
    expected.extend([
        ("README.md", format!("Texts up to {} tokens", commas(LONGEST_TEXT))),
        ("README.md", format!("`temperature` stops at {MOST_TEMPERATURE}")),
        (install, format!("The default is {PORT}")),
        (install, format!("`{MODEL_NAME}`")),
        (install, format!("Omni needs {DRIVER} or newer")),
        (install, format!("{:.0}% of its normal power", POWER_SHARE * 100.0)),
        (install, format!("{:.0} W and {} MHz on an RTX 3060 Ti", 200.0 * POWER_SHARE, commas((2100.0 * CLOCK_SHARE).round() as usize))),
        (server, format!("`--port` (default {SERVE_PORT})")),
        (server, format!("`--ctx {LONGEST_TEXT}`")),
        (server, format!("`--chats`, default {CHATS}")),
        (server, format!("`--park-gb` (default {PARK_GB})")),
        (server, format!("every {} tokens of a prompt", commas(READ_STEP))),
        (server, format!("at least {SAVE_POINTS_APART} tokens apart")),
        (server, format!("A chat keeps up to {SAVE_POINTS}")),
        (server, format!("After {SAVE_AFTER_SECS} s without requests")),
        (server, format!("repeats {COPY_AFTER} tokens")),
        (server, format!("up to {MOST_COPY} tokens at a time")),
        (server, format!("64 to {} tokens", commas(MOST_PICTURE_TOKENS))),
        (server, format!("an answer can have {} tokens", commas(LONGEST_ANSWER))),
        (server, format!("half of an answer's limit, and {} tokens at most", commas(MOST_THINKING))),
        (server, format!("values from {MOST_TEMPERATURE} to 2 count as {MOST_TEMPERATURE}")),
        (server, format!("Inkling uses {INKLING_TEMPERATURE}")),
        (server, format!("Inkling's highest is {INKLING_TEMPERATURE}")),
    ]);
    let wrong: Vec<String> = expected.iter().filter(|(file, s)| !read(file).contains(s.as_str())).map(|(file, s)| format!("  {file} should say: {s}")).collect();
    assert!(wrong.is_empty(), "the docs don't match src/settings.rs:\n{}", wrong.join("\n"));
}

/// docs/benchmark.md is the place for results. The README repeats the main ones.
#[test]
fn readme_results_are_in_the_benchmark() {
    let (readme, benchmark) = (std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md")).unwrap(), read("docs/benchmark.md"));
    let is_result = |l: &&str| l.starts_with('|') && (l.ends_with(" tokens/s |") || l.trim_end_matches(" |").rsplit("| ").next().is_some_and(|r| r.split_once(" of ").is_some_and(|(a, b)| a.parse::<u32>().is_ok() && b.parse::<u32>().is_ok())));
    let rows: Vec<&str> = readme.lines().filter(is_result).collect();
    assert!(rows.len() >= 12, "the README's results are missing");
    for row in rows {
        let result = row.trim_matches('|').rsplit('|').next().unwrap().trim();
        assert!(benchmark.contains(result), "docs/benchmark.md doesn't have this result from the README: {row}");
    }
}

#[test]
fn no_measured_speeds_in_comments() {
    let mut folders = vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
                continue;
            }
            for (i, line) in std::fs::read_to_string(&path).unwrap().lines().enumerate() {
                let comment = line.find("//").map_or("", |at| &line[at..]);
                assert!(!comment.contains("tokens/s") && !comment.contains("tokens per second"), "{}:{}: speeds belong in docs/benchmark.md", path.display(), i + 1);
            }
        }
    }
}
