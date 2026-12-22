import re

def parse_duration(s):
    if not s:
        raise ValueError("empty string")
    m = re.fullmatch(r'(0|[1-9][0-9]*)h?(0|[1-9][0-9]*)m?(0|[1-9][0-9]*)s?', s)
    if not m:
        raise ValueError(f"malformed duration: {s!r}")
    h, mi, sec = (int(g) for g in m.groups())
    return h * 3600 + mi * 60 + sec
