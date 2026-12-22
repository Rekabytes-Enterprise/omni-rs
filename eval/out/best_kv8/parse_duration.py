import re

def parse_duration(s):
    if not s:
        raise ValueError("empty string")
    m = re.fullmatch(r'(0|[1-9][0-9]*)(h)?(0|[1-9][0-9]*)(m)?(0|[1-9][0-9]*)(s)?', s)
    if not m:
        raise ValueError(f"malformed duration: {s!r}")
    h, _, m_, _, s_, _ = m.groups()
    return int(h or 0) * 3600 + int(m_ or 0) * 60 + int(s_ or 0)
