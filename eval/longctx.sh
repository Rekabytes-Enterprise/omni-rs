#!/bin/bash
# Long-context code test: the whole of src/cuda.rs plus three questions whose
# answers can be checked in the source. usage: eval/longctx.sh LABEL [flags...]
set -u
cd "$(dirname "$0")/.."
label=$1; shift
out=eval/out/long-$label; mkdir -p "$out"
{
  echo "Here is the Rust source file src/cuda.rs of an inference engine:"
  echo '```rust'
  cat src/cuda.rs
  echo '```'
  echo "Answer from the code above, briefly, one numbered line each:"
  echo "1. What value does the constant TIER_FILL_PER_CALL have, and what is TIER_MARGIN?"
  echo "2. In stream_count, what does the cost of streaming g experts compare, and which g does it return when costs are equal?"
  echo "3. Which function restores GPU DeltaNet states from snapshots during rollback, and what error does it give when no snapshot covers the position?"
} > "$out/prompt.txt"
./target/release/omni generate ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --prompt-file "$out/prompt.txt" --max-tokens 400 --gpu --threads 4 --cpus 6,7,14,15 --vram-gb 8.2 "$@" > "$out/answer.txt" 2> "$out/log.txt" < /dev/null
grep -E "^\[prompt|generated|RAM:" "$out/log.txt"
cat "$out/answer.txt"
