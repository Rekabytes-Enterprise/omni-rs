#!/usr/bin/env python3
"""Checks that a change to Omni didn't make its answers worse.

  eval/bench.py run LABEL [part ...]   ask the running server (port 8090), save eval/results/LABEL.json
  eval/bench.py exact LABEL            compare the engine with the exact CPU reference (needs the card free)
  eval/bench.py compare OLD NEW        show what got better or worse

Parts: code (HumanEval, 164 tasks), math (GSM8K, first 150), tools, facts, language, and pictures (40 questions
about the 20 pictures in eval/pictures), which only runs when it's named and needs a server with --images.
On Windows select parts explicitly. The code part needs the Linux sandbox. OMNI_MODEL overrides the GGUF for exact.
For `run`, --model NAME picks one of the server's models and --port another port.
A run that was stopped goes on where it left off. Test data is kept in ~/.cache/omni-ref.
"""
import base64, gzip, json, math, os, re, subprocess, sys, time, unicodedata, urllib.request as web

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.expanduser("~/.cache/omni-ref/")
MODEL = os.path.expanduser(os.environ.get("OMNI_MODEL", "~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"))
SOURCES = {
    "he.jsonl.gz": "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
    "gsm8k.jsonl": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
}

OPTIONS = {"model": None, "port": "8090"}


def data(name):
    path = DATA + "bench/" + name
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        web.urlretrieve(SOURCES[name], path)
    return path


def ask(text, limit, picture=None, **more):
    if picture:
        kind = "png" if picture.endswith(".png") else "jpeg"
        with open(picture, "rb") as f:
            url = f"data:image/{kind};base64,{base64.b64encode(f.read()).decode()}"
        text = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]
    body = dict(messages=[{"role": "user", "content": text}], max_tokens=limit, reasoning_effort="none", **more)
    if OPTIONS["model"]:
        body["model"] = OPTIONS["model"]
    req = web.Request(f"http://127.0.0.1:{OPTIONS['port']}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.time()
    reply = json.load(web.urlopen(req, timeout=900))
    message = reply["choices"][0]["message"]
    return message.get("content") or "", message.get("tool_calls") or [], reply["usage"]["completion_tokens"], time.time() - start


def passes(program):
    """Runs a program with no network, no home folder, 2 GB of memory and 10 s."""
    box = ["bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--unshare-all", "--die-with-parent", "prlimit", "--as=2000000000", "python3", "-"]
    try:
        return subprocess.run(box, input=program, text=True, capture_output=True, timeout=10).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def code():
    for line in gzip.open(data("he.jsonl.gz"), "rt", encoding="utf-8"):
        t = json.loads(line)
        def judge(answer, _, t=t):
            m = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, re.S)
            return passes(f"{t['prompt']}\n    pass\n\n{m[1] if m else answer}\n\n{t['test']}\n\ncheck({t['entry_point']})\n")
        yield t["task_id"], "Complete this Python function. Reply with the whole function, imports included, in one python code block and nothing else.\n\n```python\n" + t["prompt"] + "```", 900, {}, judge


def numbers(s):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))]


def maths():
    for i, line in enumerate(open(data("gsm8k.jsonl"), encoding="utf-8")):
        if i == 150:
            break
        t = json.loads(line)
        want = numbers(t["answer"].split("####")[1])[0]
        def judge(answer, _, want=want):
            last = numbers(answer.split("ANSWER:")[-1])
            return bool(last) and abs(last[0] - want) < 1e-6
        yield f"gsm8k/{i}", t["question"] + "\n\nWork it out in a few short steps. End with a line `ANSWER: ` followed by the number only.", 600, {}, judge


def tools():
    def tool(name, about, **args):
        return {"type": "function", "function": {"name": name, "description": about, "parameters": {
            "type": "object", "properties": {k: {"type": v} for k, v in args.items()}, "required": list(args)}}}
    box = [tool("read_file", "Reads a file.", path="string"), tool("run_command", "Runs a shell command.", command="string"),
           tool("write_file", "Writes a file.", path="string", content="string"), tool("search", "Searches the code for a text.", text="string"),
           tool("set_timer", "Sets a timer.", minutes="integer")]
    cases = [("Read src/main.rs", "read_file", "path", "src/main.rs"), ("Open README.md", "read_file", "path", "README.md"),
             ("Show me what is in config/app.toml", "read_file", "path", "config/app.toml"), ("What does Cargo.toml contain?", "read_file", "path", "Cargo.toml"),
             ("Show me the git status", "run_command", "command", "git status"), ("Run the tests with cargo test", "run_command", "command", "cargo test"),
             ("List the files in this folder", "run_command", "command", "ls"), ("How much disk space is free?", "run_command", "command", "df"),
             ("Create a file notes.txt with the text hello world", "write_file", "content", "hello world"), ("Write the number 42 to answer.txt", "write_file", "content", "42"),
             ("Make an empty Python main guard in run.py", "write_file", "content", "__main__"), ("Save the word \"siap\" in status.txt", "write_file", "path", "status.txt"),
             ("Find where parse_duration is used", "search", "text", "parse_duration"), ("Search the code for TODO", "search", "text", "TODO"),
             ("Where is the function make_plan defined?", "search", "text", "make_plan"), ("Look for the text \"out of memory\" in the code", "search", "text", "out of memory"),
             ("Set a timer for 5 minutes", "set_timer", "minutes", "5"), ("Remind me in half an hour", "set_timer", "minutes", "30"),
             ("Tolong set timer 10 minit", "set_timer", "minutes", "10"), ("Buka fail docs/plan.md", "read_file", "path", "docs/plan.md")]
    for i, (text, name, arg, part) in enumerate(cases):
        def judge(_, calls, name=name, arg=arg, part=part):
            if not calls or calls[0]["function"]["name"] != name:
                return False
            args = json.loads(calls[0]["function"]["arguments"])
            return part in str(args.get(arg, "")) and (arg != "minutes" or args[arg] == int(part))
        yield f"tools/{i} {text}", text, 300, {"tools": box}, judge


FACTS = ["Osman Baki", "nine brass compasses", "05:40", "velvet-otter-62", "walnut"]


def facts():
    for name in ("p8k", "p32k"):
        yield f"facts/{name}", open(f"{DATA}long/{name}.txt", encoding="utf-8").read(), 250, {}, lambda a, _: all(f.lower() in a.lower() for f in FACTS)


def latin(text, _):
    """No letters from other scripts, no word twice in a row, and not cut short."""
    odd = [c for c in text if c.isalpha() and not unicodedata.name(c, "").startswith(("LATIN", "MICRO", "GREEK"))]
    return not odd and not re.search(r"\b(\w{3,}) \1\b", text) and len(text) > 80


def language():
    asks = ["Ringkaskan sejarah Terengganu dalam lima ayat.", "Terangkan cara membuat nasi lemak dalam lima langkah.", "Tulis e-mel ringkas meminta cuti dua hari.",
            "Apakah beza antara RAM dan SSD? Jawab dalam satu perenggan.", "Beri lima tip menjimatkan elektrik di rumah.", "Explain how a car engine works in about 150 words.",
            "Write a short story about a fisherman in Terengganu, about 150 words.", "Explain compound interest with one example.",
            "Give me 10 unusual business ideas for a small town, one line each.", "Write a polite reply to a customer whose order is late."]
    for heat in (0, 0.7):
        for i, text in enumerate(asks):
            yield f"language/{i} at {heat}", text, 400, {"temperature": heat}, latin


def plain(s):
    """An answer without what doesn't matter: case, extra spaces, and marks around it."""
    return " ".join(s.split()).strip(" .`*\"'").lower()


def pictures():
    folder = ROOT + "/eval/pictures/"
    with open(folder + "questions.json", encoding="utf-8") as f:
        cases = json.load(f)
    for c in cases:
        judge = lambda answer, _, c=c: plain(answer) in [plain(a) for a in c["answers"]]
        # Room for a model that always thinks a little.
        yield f"{c['picture']}: {c['question']}", c["question"] + "\n\nReply with the answer only, without units or a sentence.", 1000, {"picture": folder + c["picture"], "temperature": 0}, judge


PARTS = {"code": code, "math": maths, "tools": tools, "facts": facts, "language": language, "pictures": pictures}


def path(label):
    return f"{ROOT}/eval/results/{label}.json"


def load(label):
    try:
        with open(path(label), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def save(label, result):
    os.makedirs(os.path.dirname(path(label)), exist_ok=True)
    with open(path(label) + ".new", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=0, ensure_ascii=False)
    os.replace(path(label) + ".new", path(label))


def run(label, parts):
    result = load(label)
    result.setdefault("about", {"commit": subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), "date": time.strftime("%Y-%m-%d")})
    if result.setdefault("model", OPTIONS["model"]) != OPTIONS["model"]:
        sys.exit(f"{label} is a run of the model {result['model']}. Choose another label.")
    parts = parts or [p for p in PARTS if p != "pictures"]
    if "code" in parts and not sys.platform.startswith("linux"):
        sys.exit("The code part requires Linux with bwrap and prlimit. Select parts explicitly, e.g. run LABEL tools language.")
    for part in parts:
        done = result.setdefault(part, {})
        for name, text, limit, more, judge in PARTS[part]():
            if name in done:
                continue
            answer, calls, tokens, seconds = ask(text, limit, **more)
            try:
                right = bool(judge(answer, calls))
            except Exception:  # an answer of the wrong shape is a wrong answer
                right = False
            done[name] = {"right": right, "tokens": tokens, "seconds": round(seconds, 2), "answer": answer or json.dumps(calls, ensure_ascii=False)}
            save(label, result)
        print(f"{part:<9} {sum(d['right'] for d in done.values())} of {len(done)}", flush=True)
        for name, d in done.items():
            if not d["right"]:
                print("   wrong:", name)


def exact(label):
    result = load(label)
    for name in ("prose", "code", "mixed"):
        executable = os.path.join(ROOT, "target", "release", "omni.exe" if os.name == "nt" else "omni")
        out = subprocess.run([executable, "reference", MODEL, "--file", f"{DATA}bench/exact-{name}.txt", "--compare-gpu"], capture_output=True, encoding="utf-8")
        result.setdefault("exact", {})[name] = out.stdout[-3000:]
        save(label, result)
        print(f"== {name} (exit {out.returncode})\n{out.stdout[-1200:]}{out.stderr[-600:] if out.returncode else ''}", flush=True)


def compare(old, new):
    a, b = load(old), load(new)
    for part in PARTS:
        both = [n for n in a.get(part, {}) if n in b.get(part, {})]
        if not both:
            continue
        worse = [n for n in both if a[part][n]["right"] and not b[part][n]["right"]]
        better = [n for n in both if b[part][n]["right"] and not a[part][n]["right"]]
        n = len(worse) + len(better)
        chance = min(1, 2 * sum(math.comb(n, k) for k in range(min(len(worse), len(better)) + 1)) / 2**n) if n else 1
        same = sum(a[part][x]["answer"] == b[part][x]["answer"] for x in both)
        score = [sum(r[part][x]["right"] for x in both) for r in (a, b)]
        verdict = "WORSE" if len(worse) > len(better) and chance < 0.05 else "ok"
        print(f"{part:<9} {score[0]} -> {score[1]} of {len(both)}  {verdict} (chance of this by luck {chance:.0%}; {same} answers word for word the same)")
        for title, names in (("now wrong", worse), ("now right", better)):
            if names:
                print(f"   {title}: " + ", ".join(names))


if __name__ == "__main__":
    words = sys.argv[1:]
    for name in OPTIONS:
        if f"--{name}" in words[:-1]:
            at = words.index(f"--{name}")
            OPTIONS[name] = words[at + 1]
            del words[at:at + 2]
    match words:
        case ["run", label, *parts]: run(label, parts)
        case ["exact", label]: exact(label)
        case ["compare", old, new]: compare(old, new)
        case _: sys.exit(__doc__)
