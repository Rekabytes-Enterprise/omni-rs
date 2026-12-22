import re

def parse_duration(s):
    if not s:
        raise ValueError("empty string")
    m = re.fullmatch(r'(0|[1-9]\d*)h?(0|[1-9]\d*)m?(0|[1-9]\d*)s?', s)
    if not m:
        raise ValueError(f"malformed duration: {s!r}")
    h, mi, se = (int(g) for g in m.groups())
    return h * 3600 + mi * 60 + se
