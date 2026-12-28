#!/bin/bash
# Runs every task with one engine configuration and scores it.
# usage: eval/run.sh LABEL [extra omni flags...]
set -u
cd "$(dirname "$0")/.."
label=$1; shift
out=eval/out/$label; mkdir -p "$out"
M=~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
python3 -c 'import json; [print(t["id"] + "\t" + t["prompt"]) for t in json.load(open("eval/tasks/tasks.json"))]' | while IFS=$'\t' read -r id prompt; do
  full="$prompt Reply with one python code block that contains only the code (no tests or example usage), then at most two sentences of explanation."
  ./target/release/omni generate "$M" --prompt "$full" --max-tokens 900 --gpu --threads 4 --cpus 6,7,14,15 --vram-gb 8.2 "$@" > "$out/$id.txt" 2> "$out/$id.log" < /dev/null
  python3 - "$out/$id.txt" "$out/$id.py" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"```(?:python|py)?\s*\n(.*?)```", t, re.S)
open(sys.argv[2], "w").write(m.group(1) if m else "")
PY
  score=$(timeout 60 python3 eval/tasks/tests.py "$id" "$out/$id.py" 2>&1 | tail -1)
  speed=$(grep -oE "[0-9.]+ tokens/s\]" "$out/$id.log" | tail -1 | tr -d ']')
  ntok=$(grep -oE "generated [0-9]+ tokens" "$out/$id.log" | grep -oE "[0-9]+")
  printf "%-16s %-6s %5s tok %-14s %s\n" "$id" "$label" "$ntok" "$speed" "$score"
done
