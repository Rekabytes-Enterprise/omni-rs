#!/usr/bin/env python3
"""Live terminal dashboard for omni serve on rkb: GPU, RAM, speed, errors.

Reads only: nvidia-smi, /proc, the service's cgroup and its journal.
Run it in a terminal (`omni-dash.py`), or `--once` to print one frame.
Ctrl-C quits.
"""
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque

SERVICE = "omni-serve"
INTERVAL = 2.0
HISTORY = 120  # samples kept for the graphs (4 minutes at 2 s)

# Colours (ANSI 256).
RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
GREEN, YELLOW, RED, CYAN, GREY, PINK = (f"\033[38;5;{n}m" for n in (114, 221, 203, 81, 245, 211))
SPARK = "▁▂▃▄▅▆▇█"

# clocks_event_reasons bits that mean the card is in trouble.
BAD_FLAGS = {0x8: "HW slowdown", 0x40: "HW thermal", 0x80: "power brake"}
OK_FLAGS = {0x1: "idle", 0x4: "power cap", 0x20: "SW thermal"}


def run(cmd, timeout=5):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def gpu():
    out = run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,power.limit,utilization.gpu,"
               "memory.used,memory.total,clocks.sm,clocks_event_reasons.active",
               "--format=csv,noheader,nounits"])
    if not out:
        return None
    try:
        t, p, pl, u, mu, mt, clk, flags = [x.strip() for x in out.strip().split(",")]
        return {"temp": float(t), "power": float(p), "limit": float(pl), "util": float(u),
                "vram": float(mu), "vram_total": float(mt), "clock": float(clk), "flags": int(flags, 16)}
    except ValueError:
        return None


def service():
    out = run(["systemctl", "--user", "show", SERVICE, "-p", "ActiveState", "-p", "NRestarts",
               "-p", "MainPID", "-p", "ControlGroup", "-p", "ActiveEnterTimestampMonotonic"])
    info = dict(line.split("=", 1) for line in (out or "").splitlines() if "=" in line)
    s = {"state": info.get("ActiveState", "unknown"), "restarts": info.get("NRestarts", "?"),
         "pid": int(info.get("MainPID", "0") or 0), "since": None,
         "mem": None, "mem_max": None, "anon": None, "file": None}
    try:
        started = int(info.get("ActiveEnterTimestampMonotonic", "0")) / 1e6
        if started:
            s["since"] = time.monotonic() - started
    except ValueError:
        pass
    cg = info.get("ControlGroup")
    if cg:
        base = "/sys/fs/cgroup" + cg
        try:
            s["mem"] = int(open(base + "/memory.current").read())
            m = open(base + "/memory.max").read().strip()
            s["mem_max"] = None if m == "max" else int(m)
        except OSError:
            pass
    if s["pid"]:
        try:
            for line in open(f"/proc/{s['pid']}/status"):
                if line.startswith("RssAnon:"):
                    s["anon"] = int(line.split()[1]) * 1024
                elif line.startswith("RssFile:"):
                    s["file"] = int(line.split()[1]) * 1024
        except OSError:
            pass
    return s


def system_ram():
    m = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0]) * 1024
    except OSError:
        return None
    return m.get("MemTotal"), m.get("MemAvailable")


READ_RE = re.compile(r"read (\d+) new tokens in ([\d.]+) s \(([\d.]+) tokens/s\); wrote (\d+) tokens in ([\d.]+) s \(([\d.]+) tokens/s\)")
REQ_RE = re.compile(r"request: (\d+) prompt tokens \((\d+) reused\), (\d+) answer tokens, (\w+), ([\d.]+) s; conversation at (\d+) tokens")
SWITCH_RE = re.compile(r'switching from model "([^"]+)" to "([^"]+)"')
READY_RE = re.compile(r'\("([^"]+)" loaded\)')


def journal():
    out = run(["journalctl", "--user", "-u", SERVICE, "-n", "300", "--no-pager", "-o", "short-unix"]) or ""
    j = {"model": None, "last": None, "req": None, "writes": [], "busy": None, "events": []}
    for line in out.splitlines():
        ts_text, _, msg = line.partition(" ")
        try:
            ts = float(ts_text)
        except ValueError:
            continue
        msg = msg.split(": ", 1)[-1]
        if m := SWITCH_RE.search(msg):
            j["model"] = m.group(2)
            j["events"].append((ts, f"switch → {m.group(2)}"))
        elif m := READY_RE.search(msg):
            j["model"] = m.group(1)
            j["events"].append((ts, "server started"))
        elif m := READ_RE.search(msg):
            j["last"] = {"read_n": int(m.group(1)), "read_tps": float(m.group(3)),
                         "wrote_n": int(m.group(4)), "write_tps": float(m.group(6)), "ts": ts}
            if int(m.group(4)) >= 20:
                j["writes"].append(float(m.group(6)))
        elif m := REQ_RE.search(msg):
            j["req"] = {"prompt": int(m.group(1)), "reused": int(m.group(2)), "answer": int(m.group(3)),
                        "reason": m.group(4), "secs": float(m.group(5)), "convo": int(m.group(6)), "ts": ts}
        elif "request failed" in msg or "client left" in msg:
            j["events"].append((ts, msg.strip("[]")[:60]))
    return j


def xid_count():
    # journalctl -g exits 1 when nothing matches, which here is the good case.
    try:
        r = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", "-g", "NVRM: Xid"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode not in (0, 1) or "No journal files" in r.stderr:
        return None
    return len([l for l in r.stdout.splitlines() if "Xid" in l])


# ---------------------------------------------------------------- drawing --

def bar(value, top, width, colour):
    frac = 0 if not top else max(0.0, min(1.0, value / top))
    full = int(round(frac * width))
    return colour + "█" * full + GREY + "░" * (width - full) + RESET


def spark(values, width, top=None, colour=CYAN):
    vals = list(values)[-width:]
    if not vals:
        return GREY + "·" * width + RESET
    hi = top if top else max(vals) or 1
    chars = "".join(SPARK[min(7, max(0, int(v / hi * 7.999)))] for v in vals)
    return colour + chars.rjust(width, " ") + RESET


def level(v, warn, bad):
    return RED if v >= bad else YELLOW if v >= warn else GREEN


def gb(n):
    return "—" if n is None else f"{n / 1e9:.1f} GB"


def ago(secs):
    if secs is None:
        return "—"
    secs = int(secs)
    if secs < 60:
        return f"{secs}s"
    if secs < 3600:
        return f"{secs // 60}m {secs % 60:02d}s"
    return f"{secs // 3600}h {secs // 60 % 60:02d}m"


def section(title, width):
    return f"{BOLD}{PINK}{title}{RESET} {GREY}{'─' * max(0, width - len(title) - 1)}{RESET}"


def frame(g, s, ram, j, xid, hist, width):
    w = max(50, min(width, 110))
    label = 12
    barw = max(10, w - label - 22)
    lines = []
    now = time.time()

    # Header.
    state = s["state"]
    sc = GREEN if state == "active" else YELLOW if state in ("activating", "reloading") else RED
    lines.append(f"{BOLD}rkb · omni{RESET}  {sc}● {state}{RESET}  {GREY}up {ago(s['since'])} · restarts {s['restarts']} · {time.strftime('%H:%M:%S')}{RESET}")
    lines.append(f"{GREY}model{RESET} {BOLD}{j['model'] or '—'}{RESET}")
    lines.append("")

    # GPU.
    lines.append(section("GPU", w))
    if g is None:
        lines.append(f"{RED}nvidia-smi isn't answering — check the driver errors panel{RESET}")
    else:
        tc = level(g["temp"], 78, 83)
        lines.append(f"{'temp':<{label}}{bar(g['temp'], 90, barw, tc)} {tc}{g['temp']:>4.0f} °C{RESET}")
        pc = level(g["power"] / g["limit"] * 100, 75, 90)
        lines.append(f"{'power':<{label}}{bar(g['power'], g['limit'], barw, pc)} {pc}{g['power']:>4.0f} W{RESET} {GREY}/ {g['limit']:.0f}{RESET}")
        lines.append(f"{'busy':<{label}}{bar(g['util'], 100, barw, CYAN)} {CYAN}{g['util']:>4.0f} %{RESET}")
        lines.append(f"{'VRAM':<{label}}{bar(g['vram'], g['vram_total'], barw, CYAN)} {CYAN}{g['vram'] / 1024:>4.1f} GB{RESET} {GREY}/ {g['vram_total'] / 1024:.1f}{RESET}")
        bad = [name for bit, name in BAD_FLAGS.items() if g["flags"] & bit]
        okf = [name for bit, name in OK_FLAGS.items() if g["flags"] & bit]
        if bad:
            flag_text = f"{RED}{BOLD}⚠ {', '.join(bad)}{RESET} {GREY}(0x{g['flags']:x}){RESET}"
        else:
            flag_text = f"{GREEN}ok{RESET} {GREY}{', '.join(okf)} (0x{g['flags']:x}) · {g['clock']:.0f} MHz{RESET}"
        lines.append(f"{'flags':<{label}}{flag_text}")
    graphw = w - label - 12
    lines.append(f"{GREY}{'temp 4m':<{label}}{RESET}{spark(hist['temp'], graphw, 90, YELLOW)} {GREY}max {max(hist['temp'], default=0):.0f}°{RESET}")
    lines.append(f"{GREY}{'power 4m':<{label}}{RESET}{spark(hist['power'], graphw, 200, PINK)} {GREY}max {max(hist['power'], default=0):.0f} W{RESET}")
    lines.append(f"{GREY}{'busy 4m':<{label}}{RESET}{spark(hist['util'], graphw, 100, CYAN)}")
    lines.append("")

    # RAM.
    lines.append(section("RAM", w))
    if s["mem"] is not None and s["mem_max"]:
        # Mostly cached model file, which Linux drops as needed, so being at
        # the cap is normal. The program's own memory is the number to watch.
        lines.append(f"{'service':<{label}}{bar(s['mem'], s['mem_max'], barw, CYAN)} {CYAN}{s['mem'] / 1e9:>4.1f} GB{RESET} {GREY}/ {s['mem_max'] / 1e9:.1f} cap{RESET}")
    oc = level((s["anon"] or 0) / 1e9, 2, 4)
    lines.append(f"{'':<{label}}{GREY}own {RESET}{oc}{gb(s['anon'])}{RESET}{GREY} · model file cached {gb(s['file'])} (normal near the cap){RESET}")
    if ram and ram[0]:
        used = ram[0] - ram[1]
        lines.append(f"{'rkb total':<{label}}{bar(used, ram[0], barw, level(used / ram[0] * 100, 80, 92))} {used / 1e9:>4.1f} GB {GREY}/ {ram[0] / 1e9:.0f} · {ram[1] / 1e9:.1f} free{RESET}")
    lines.append("")

    # Speed.
    lines.append(section("SPEED", w))
    last, req = j["last"], j["req"]
    if last:
        lines.append(f"{'last answer':<{label}}{BOLD}{last['write_tps']:.1f}{RESET} tokens/s {GREY}({last['wrote_n']} tokens) · read {last['read_n']} at {last['read_tps']:.0f}/s · {ago(now - last['ts'])} ago{RESET}")
    else:
        lines.append(f"{GREY}no requests yet{RESET}")
    if req:
        cc = level(req["convo"] / 262144 * 100, 50, 85)
        lines.append(f"{'chat size':<{label}}{bar(req['convo'], 262144, barw, cc)} {cc}{req['convo'] / 1000:>5.1f}K{RESET} {GREY}/ 262K · {req['reused']}/{req['prompt']} reused{RESET}")
    if j["writes"]:
        lines.append(f"{GREY}{'tokens/s':<{label}}{RESET}{spark(j['writes'], graphw, 45, GREEN)} {GREY}last {min(len(j['writes']), graphw)} answers{RESET}")
    lines.append("")

    # Health.
    lines.append(section("HEALTH", w))
    if xid is None:
        lines.append(f"{'GPU errors':<{label}}{GREY}can't read the kernel log{RESET}")
    elif xid:
        lines.append(f"{'GPU errors':<{label}}{RED}{BOLD}⚠ {xid} Xid since boot — see the driver errors panel{RESET}")
    else:
        lines.append(f"{'GPU errors':<{label}}{GREEN}none since boot{RESET}")
    for ts, text in j["events"][-3:]:
        lines.append(f"{GREY}{time.strftime('%H:%M', time.localtime(ts))}{RESET}  {text}")
    return lines


def main():
    once = "--once" in sys.argv
    hist = {"temp": deque(maxlen=HISTORY), "power": deque(maxlen=HISTORY), "util": deque(maxlen=HISTORY)}
    xid, xid_at = None, 0.0
    if not once:
        sys.stdout.write("\033[?1049h\033[?25l")  # alternate screen, hide cursor
    try:
        while True:
            g = gpu()
            if g:
                hist["temp"].append(g["temp"])
                hist["power"].append(g["power"])
                hist["util"].append(g["util"])
            if time.monotonic() - xid_at > 30:
                xid, xid_at = xid_count(), time.monotonic()
            cols, rows = shutil.get_terminal_size((100, 40))
            lines = frame(g, service(), system_ram(), journal(), xid, hist, cols)
            if once:
                print("\n".join(lines))
                return
            out = "\033[H" + "\n".join(l + "\033[K" for l in lines[:rows]) + "\033[J"
            sys.stdout.write(out)
            sys.stdout.flush()
            time.sleep(INTERVAL)
    except KeyboardInterrupt:
        pass
    finally:
        if not once:
            sys.stdout.write("\033[?25h\033[?1049l")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
