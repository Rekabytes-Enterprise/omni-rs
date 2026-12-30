#!/bin/bash
# The big coding benchmark: Pi and the running server (port 8090) build a SQL database, then add features to it.
# usage: eval/sql/run.sh [FOLDER]   FOLDER gets the code, logs and scores (default: a new folder in /tmp)
# LIMIT is the most seconds for each part (default 3000). Needs Pi (~/.local/bin/pi), bwrap and journalctl.
# The AI works in a locked box that can't see this project, so it can't read the hidden tests.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$(mktemp -d /tmp/omni-sql.XXXXXX)}
mkdir -p "$out"; out=$(cd "$out" && pwd)
[ -e "$out/work" ] && { echo "$out already has a run in it; choose another folder" >&2; exit 1; }
curl -sf -m 5 http://127.0.0.1:8090/v1/models > /dev/null || { echo "the server isn't answering on port 8090" >&2; exit 1; }
node=$(readlink -f ~/.local/bin/node)
modules=$(readlink -f ~/.local/lib/node_modules)
mkdir "$out/work" "$out/agent"
cp "$here/models.json" "$out/agent/"
box=(bwrap --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin
  --proc /proc --dev /dev --tmpfs /tmp --unshare-pid --die-with-parent --clearenv --setenv PATH /usr/bin)
echo "results in $out"
for part in 1 2; do
  start=$(date +%s); code=0
  timeout "${LIMIT:-3000}" "${box[@]}" --ro-bind /etc/passwd /etc/passwd --ro-bind /etc/hosts /etc/hosts --ro-bind /etc/alternatives /etc/alternatives \
    --dir /home/t --setenv HOME /home/t --ro-bind "$node" /opt/node --ro-bind "$modules" /opt/lib \
    --bind "$out/agent" /agent --bind "$out/work" /work --chdir /work --setenv PI_OFFLINE 1 --setenv PI_CODING_AGENT_DIR /agent \
    prlimit --as=60000000000 /opt/node /opt/lib/@earendil-works/pi-coding-agent/dist/bundle/cli.js \
    --provider omni --model qwen4-35b --thinking medium --mode json "$(cat "$here/part$part.txt")" \
    < /dev/null > "$out/part$part.jsonl" 2> "$out/part$part.err" || code=$?
  echo "part $part: $(( $(date +%s) - start )) s, exit $code (124 means the time limit stopped it)"
  journalctl --user -u omni-serve --since "@$start" --no-pager -o cat > "$out/part$part.omni.log" || true
  cp -r "$out/work" "$out/part$part"
  "${box[@]}" --unshare-net --ro-bind "$out/part$part" /code --ro-bind "$here/tests.py" /tests.py --chdir /tmp \
    prlimit --as=4000000000 python3 -B /tests.py /code -v > "$out/part$part.score" 2>&1 || true
  grep '^PART' "$out/part$part.score" || echo "no score: $(tail -1 "$out/part$part.score")"
done
