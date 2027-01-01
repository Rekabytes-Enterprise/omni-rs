#!/usr/bin/env python3
"""Draws the pictures for part 3 of the benchmark with Chrome. They are in Git already, so this is only to change them.

  eval/pictures/make.py [NAME ...]

The names, companies and numbers in them are made up. questions.json has the questions and the right answers.
"""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
INK, BLUE, RED, GREEN, GOLD, GREY = "#1c2333", "#2f6fdb", "#d33f3f", "#2e9e5b", "#e0a100", "#8a93a6"
PICTURES = {}


def picture(name, width, height):
    def add(f):
        PICTURES[name] = (width, height, f)
        return f
    return add


def svg(w, h, inside):
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">{inside}</svg>'


def label(x, y, s, size=18, color=INK, anchor="start", more=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" {more}>{s}</text>'


def box(x, y, w, h, color, more=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" {more}/>'


def line(x1, y1, x2, y2, color=INK, width=2, more=""):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" {more}/>'


def table(rows, css="", first="th"):
    cells = lambda r, t: "".join(f"<{t}>{c}</{t}>" for c in r)
    return f"<style>table{{border-collapse:collapse}}td,th{{border:1px solid #c9cfdb;padding:10px 16px;text-align:left}}th{{background:#eef1f7}}{css}</style><table><tr>{cells(rows[0], first)}</tr>" + "".join(f"<tr>{cells(r, 'td')}</tr>" for r in rows[1:]) + "</table>"


# Screens


@picture("terminal.png", 1920, 1080)
def terminal():
    tests = ["test_add_item", "test_remove_item", "test_empty_cart", "test_total_with_tax", "test_discount_code", "test_save_and_load", "test_two_users", "test_stock_limit"]
    out = "$ python3 -m pytest -v\n" + "=" * 29 + " test session starts " + "=" * 29 + "\nplatform linux -- Python 3.12.4, pytest-8.3.2\ncollected 8 items\n\n"
    for i, t in enumerate(tests):
        bad = t == "test_discount_code"
        out += f'tests/test_cart.py::{t} <b style="color:{"#ff6b6b" if bad else "#6bd68a"}">{"FAILED" if bad else "PASSED"}</b>{" " * (28 - len(t))}[{(i + 1) * 100 // 8:3}%]\n'
    out += "\n" + "=" * 35 + " FAILURES " + "=" * 35 + "\n" + "_" * 30 + " test_discount_code " + "_" * 30 + "\n\n    def test_discount_code():\n        cart = Cart()\n        cart.add('lamp', 84.50)\n        cart.use_code('SAVE10')\n&gt;       assert cart.total() == 76.05\n"
    out += '<span style="color:#ff6b6b">E       assert 74.5 == 76.05\nE        +  where 74.5 = total()</span>\n\ntests/test_cart.py:47: AssertionError\n' + "=" * 25 + " 1 failed, 7 passed in 0.38s " + "=" * 25 + "\n$ "
    return f'<body style="background:#14171f;color:#d8dce6"><pre style="font:19px/1.45 DejaVu Sans Mono;margin:30px">{out}</pre>'


@picture("code.png", 1280, 800)
def code():
    src = '''def parse_size(text):
    """Turns '10 MB' into bytes."""
    units = {"B": 1, "KB": 1000, "MB": 1000000}
    number, unit = text.split()
    return int(number) * units[unit]


def newest(files, limit=12):
    files = sorted(files, key=lambda f: f.time)
    return files[:limit]


def free_space(disks):
    total = 0
    for disk in disks:
        if disk.online:
            total += disk.size - disk.used
    return total


class Cleaner:
    def __init__(self, folder, days=45):
        self.folder = folder
        self.days = days'''.split("\n")
    rows = "".join(f'<div style="background:{"#33384a" if i == 15 else "none"}"><span style="color:#6d7590;display:inline-block;width:50px;text-align:right;margin-right:24px">{i}</span>{l.replace("<", "&lt;")}</div>' for i, l in enumerate(src, 1))
    return f'<body style="background:#1e2230;color:#dfe3ee"><div style="background:#171a25;padding:12px 24px;font:17px Liberation Sans"><span style="background:#1e2230;padding:12px 20px">storage.py</span> <span style="padding:12px 20px;color:#8a93a6">main.py</span> <span style="padding:12px 20px;color:#8a93a6">README.md</span></div><pre style="font:19px/1.5 DejaVu Sans Mono;margin:16px 0">{rows}</pre><div style="position:fixed;bottom:0;width:100%;background:#2f6fdb;padding:6px 24px;font:16px Liberation Sans">Ln 15, Col 22 &nbsp;&nbsp; Spaces: 4 &nbsp;&nbsp; Python 3.12 &nbsp;&nbsp; branch: fix-sizes</div>'


@picture("receipt.jpg", 560, 900)
def receipt():
    items = [("2 x Notebook A5", "9.80"), ("1 x Desk lamp", "47.90"), ("3 x Blue pen", "5.40"), ("1 x USB cable 2 m", "18.50"), ("4 x AA battery", "12.00")]
    rows = "".join(f"<div style='display:flex;justify-content:space-between'><span>{a}</span><span>{b}</span></div>" for a, b in items)
    return f'<body style="background:#b9a68c"><div style="background:#fdfcf7;margin:40px 50px;padding:30px;font:20px/1.7 DejaVu Sans Mono;transform:rotate(-1.5deg)"><center><b style="font-size:26px">KEDAI SERI ALAM</b><br>Receipt 004417<br>12/03/2026 16:42</center><hr>{rows}<hr><div style="display:flex;justify-content:space-between"><b>TOTAL RM</b><b>93.60</b></div><div style="display:flex;justify-content:space-between"><span>CASH</span><span>100.00</span></div><div style="display:flex;justify-content:space-between"><span>CHANGE</span><span>6.40</span></div><hr><center>Cashier: Nadia<br>Thank you</center></div>'


@picture("phone.png", 720, 1280)
def phone():
    rows = [("Wi-Fi", 1), ("Bluetooth", 0), ("Location", 1), ("Dark mode", 0), ("Battery saver", 1), ("Airplane mode", 0), ("Auto-rotate", 0)]
    inside = "".join(f'<div style="display:flex;justify-content:space-between;align-items:center;padding:28px 36px;border-bottom:1px solid #e3e6ee;font-size:32px">{n}<span style="width:84px;height:46px;border-radius:23px;background:{BLUE if on else "#c4cad6"};position:relative"><i style="position:absolute;top:4px;left:{42 if on else 4}px;width:38px;height:38px;border-radius:50%;background:#fff"></i></span></div>' for n, on in rows)
    return f'<body style="background:#fff"><div style="display:flex;justify-content:space-between;padding:18px 36px;font-size:26px"><b>21:08</b><b>34%</b></div><h1 style="font-size:52px;margin:24px 36px">Settings</h1>{inside}<p style="padding:20px 36px;font-size:27px;color:#667">Storage: 91 GB of 128 GB used</p>'


# Charts


@picture("bars.png", 1100, 700)
def bars():
    data = [("Jan", 32), ("Feb", 45), ("Mar", 28), ("Apr", 61), ("May", 54), ("Jun", 39)]
    s = label(550, 50, "Repairs finished per month", 30, anchor="middle", more='font-weight="700"')
    for i, (m, v) in enumerate(data):
        x = 130 + i * 155
        s += box(x, 600 - v * 7.5, 95, v * 7.5, BLUE) + label(x + 47, 590 - v * 7.5, v, 24, anchor="middle") + label(x + 47, 636, m, 24, anchor="middle")
    return svg(1100, 700, s + line(90, 600, 1040, 600))


@picture("lines.png", 1100, 700)
def lines():
    north, south = [20, 30, 50, 40, 60, 70], [60, 50, 40, 50, 30, 20]
    s = label(550, 50, "Visitors per day (thousands)", 30, anchor="middle", more='font-weight="700"')
    for v in range(0, 81, 10):
        s += line(100, 600 - v * 6, 1040, 600 - v * 6, "#dde1ea", 1) + label(85, 607 - v * 6, v, 20, anchor="end")
    for i, d in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]):
        s += label(150 + i * 165, 636, d, 22, anchor="middle")
    for name, values, color, y in (("North gate", north, RED, 90), ("South gate", south, GREEN, 120)):
        points = [(150 + i * 165, 600 - v * 6) for i, v in enumerate(values)]
        s += f'<polyline fill="none" stroke="{color}" stroke-width="4" points="{" ".join(f"{x},{y}" for x, y in points)}"/>' + "".join(f'<circle cx="{x}" cy="{y}" r="7" fill="{color}"/>' for x, y in points)
        s += line(480, y - 7, 520, y - 7, color, 4) + label(530, y, name, 21)
    return svg(1100, 700, s)


@picture("pie.jpg", 900, 650)
def pie():
    from math import cos, pi, sin
    at, s = 0, label(450, 50, "Where the money went", 30, anchor="middle", more='font-weight="700"')
    for i, (name, v, color) in enumerate([("Rent", 40, BLUE), ("Food", 25, GREEN), ("Transport", 15, GOLD), ("Savings", 12, RED), ("Other", 8, GREY)]):
        a, b = at / 50 * pi - pi / 2, (at + v) / 50 * pi - pi / 2
        s += f'<path d="M300 350L{300 + 220 * cos(a)} {350 + 220 * sin(a)}A220 220 0 0 1 {300 + 220 * cos(b)} {350 + 220 * sin(b)}Z" fill="{color}" stroke="#fff" stroke-width="3"/>'
        s += label(300 + 145 * cos((a + b) / 2), 358 + 145 * sin((a + b) / 2), f"{v}%", 24, "#fff", "middle") + box(610, 220 + i * 50, 28, 28, color) + label(652, 242 + i * 50, name, 24)
        at += v
    return svg(900, 650, s)


@picture("sideways.png", 1100, 620)
def sideways():
    s = label(550, 46, "Parcels waiting, by city", 30, anchor="middle", more='font-weight="700"')
    for v in range(0, 501, 100):
        s += line(220 + v * 1.6, 80, 220 + v * 1.6, 540, "#d5dae5", 1) + label(220 + v * 1.6, 574, v, 20, anchor="middle")
    for i, (name, v) in enumerate([("Ipoh", 300), ("Kuantan", 150), ("Melaka", 400), ("Kuching", 200), ("Johor Bahru", 450)]):
        s += box(220, 96 + i * 90, v * 1.6, 54, GOLD) + label(205, 131 + i * 90, name, 23, anchor="end")
    return svg(1100, 620, s)


# Tables


@picture("staff.png", 1400, 760)
def staff():
    rows = [["ID", "Name", "Team", "City", "Started", "Days off left"], [1041, "Aina Yusof", "Support", "Ipoh", "2019-04-02", 11], [1044, "Ben Carter", "Design", "Leeds", "2021-09-13", 6], [1052, "Chong Wei", "Support", "Penang", "2018-01-22", 17],
            [1057, "Dina Patel", "Sales", "Leeds", "2023-06-05", 9], [1063, "Erik Holm", "Design", "Oslo", "2020-11-30", 3], [1068, "Farah Aziz", "Finance", "Melaka", "2022-02-14", 14], [1070, "Goran Ilic", "Support", "Zagreb", "2024-08-19", 8], [1075, "Hana Sato", "Sales", "Osaka", "2017-10-09", 21], [1082, "Ivan Petrov", "Finance", "Sofia", "2025-03-03", 5]]
    return '<body style="margin:30px;font-size:23px">' + table(rows, "table{width:100%}")


@picture("calendar.png", 1200, 860)
def calendar():
    events = {3: "Dentist 9:30", 11: "Team lunch", 16: "Server move", 19: "Flight to Kuching", 24: "Report due", 27: "Aina's birthday"}
    weeks = [["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]] + [[f"<b>{d}</b><br><small>{events.get(d, '')}</small>" if 1 <= d <= 30 else "" for d in range(w * 7, w * 7 + 7)] for w in range(5)]
    return '<body style="margin:30px"><h1 style="margin:0 0 16px">September 2026</h1>' + table(weeks, "table{width:100%;table-layout:fixed;font-size:22px}td{height:110px;vertical-align:top}small{color:#2f6fdb}")


@picture("buses.jpg", 1000, 640)
def buses():
    rows = [["Stop", "Bus 12", "Bus 40", "Bus 7X"], ["Central", "07:10", "07:25", "07:40"], ["Market", "07:18", "07:31", "-"], ["Hospital", "07:26", "07:44", "07:52"], ["Museum", "07:35", "-", "-"], ["Beach", "07:49", "08:02", "08:05"]]
    return '<body style="margin:30px;font-size:27px"><h2 style="margin:0 0 20px">Morning buses</h2>' + table(rows, "table{width:100%}td{padding:16px}")


@picture("sheet.png", 1300, 620)
def sheet():
    rows = [["", "A", "B", "C", "D", "E"], [1, "Item", "Quantity", "Price", "Sum", "Note"], [2, "Cable", 14, "3.50", "49.00", ""], [3, "Switch", 2, "120.00", "240.00", "ordered"], [4, "Router", 1, "310.00", "#REF!", "check"], [5, "Plug", 30, "0.80", "24.00", ""], [6, "Rack", 1, "275.00", "275.00", "in stock"], [7, "Fan", 6, "12.25", "73.50", "ordered"]]
    return '<body style="font:22px Liberation Sans"><div style="padding:12px 20px;border-bottom:1px solid #c9cfdb"><b>D4</b> &nbsp; | &nbsp; fx &nbsp; =B4*Prices!C9</div>' + table(rows, "table{width:100%}td:first-child{background:#eef1f7;width:50px;text-align:center}th{text-align:center}tr:nth-child(5) td:nth-child(5){outline:3px solid #2f6fdb;color:#d33f3f}")


# Drawings of how things connect


@picture("flow.png", 1100, 900)
def flow():
    def step(x, y, s, color="#dfe9fb"):
        return box(x - 130, y - 35, 260, 70, color, 'rx="10" stroke="#1c2333" stroke-width="2"') + label(x, y + 8, s, 22, anchor="middle")
    def ask(x, y, s):
        return f'<path d="M{x} {y - 65}L{x + 170} {y}L{x} {y + 65}L{x - 170} {y}Z" fill="#fff3cf" stroke="#1c2333" stroke-width="2"/>' + label(x, y + 8, s, 21, anchor="middle")
    def arrow(*p):
        return f'<polyline fill="none" stroke="#1c2333" stroke-width="3" marker-end="url(#a)" points="{" ".join(f"{x},{y}" for x, y in p)}"/>'
    s = '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#1c2333"/></marker></defs>'
    s += step(400, 60, "Order arrives") + arrow((400, 95), (400, 155)) + ask(400, 220, "In stock?") + arrow((400, 285), (400, 365)) + label(415, 330, "yes", 21) + arrow((570, 220), (720, 220)) + label(620, 208, "no", 21)
    s += step(850, 220, "Ask supplier") + arrow((850, 255), (850, 365)) + step(850, 400, "Email customer", "#fbe0e0") + ask(400, 430, "Paid?") + arrow((400, 495), (400, 585)) + label(415, 545, "yes", 21)
    s += arrow((230, 430), (150, 430), (150, 585)) + label(180, 418, "no", 21) + step(150, 620, "Send reminder", "#fbe0e0") + step(430, 620, "Pack parcel") + arrow((430, 655), (430, 745)) + step(430, 780, "Ship it", "#dcf3e4")
    return svg(1100, 900, s)


@picture("schema.png", 1200, 760)
def schema():
    def entity(x, y, name, fields):
        s = box(x, y, 300, 46, INK) + label(x + 16, y + 31, name, 23, "#fff", more='font-weight="700"') + box(x, y + 46, 300, 36 * len(fields) + 12, "#fff", 'stroke="#1c2333" stroke-width="2"')
        return s + "".join(label(x + 16, y + 78 + i * 36, f, 20) for i, f in enumerate(fields))
    s = line(360, 190, 450, 190) + line(750, 190, 840, 190) + line(600, 330, 600, 450) + line(360, 570, 450, 570)
    for x, y, t in ((368, 180, "1"), (430, 180, "N"), (758, 180, "N"), (820, 180, "1"), (610, 352, "1"), (610, 442, "N"), (368, 560, "1"), (430, 560, "N")):
        s += label(x, y, t, 20, RED)
    s += entity(60, 90, "customers", ["id", "name", "phone", "joined_at"]) + entity(450, 90, "orders", ["id", "customer_id", "courier_id", "status", "paid_at"]) + entity(840, 90, "couriers", ["id", "name", "vehicle"])
    return svg(1200, 760, s + entity(450, 450, "order_items", ["id", "order_id", "product_id", "quantity"]) + entity(60, 450, "products", ["id", "title", "price", "weight_g"]))


@picture("folders.png", 900, 760)
def folders():
    tree = """shop/
├── README.md
├── settings.toml
├── src/
│   ├── main.py
│   ├── cart.py
│   └── payment/
│       ├── card.py
│       ├── bank.py
│       └── refund.py
├── tests/
│   ├── test_cart.py
│   └── test_refund.py
└── scripts/
    ├── backup.sh
    └── deploy.sh"""
    return f'<body style="background:#fbfbf8"><pre style="font:25px/1.55 DejaVu Sans Mono;margin:36px">{tree}</pre>'


@picture("train.png", 1200, 700)
def train():
    def route(points, color, names, up=True):
        s = f'<polyline fill="none" stroke="{color}" stroke-width="12" points="{" ".join(f"{x},{y}" for x, y in points)}"/>'
        for (x, y), n in zip(points, names):
            s += f'<circle cx="{x}" cy="{y}" r="13" fill="#fff" stroke="{INK}" stroke-width="5"/>' + (label(x, y - 30, n, 22, anchor="middle") if up else label(x + 28, y + 8, n, 22))
        return s
    s = route([(120, 250), (320, 250), (520, 250), (720, 250), (920, 250), (1080, 250)], RED, ["Harbour", "Mill Road", "Old Town", "Park", "Stadium", "Airport"])
    s += route([(520, 250), (520, 360), (520, 470), (520, 580)], BLUE, ["", "Library", "Clinic", "Lakeside"], False) + route([(920, 250), (920, 360), (920, 470)], GREEN, ["", "Arena", "Zoo"], False)
    s += "".join(box(60, 520 + i * 42, 40, 14, c) + label(114, 534 + i * 42, n, 22) for i, (c, n) in enumerate(((RED, "Red line"), (BLUE, "Blue line"), (GREEN, "Green line"))))
    return svg(1200, 700, label(600, 70, "City trains", 32, anchor="middle", more='font-weight="700"') + s)


# Pages and places


@picture("signup.png", 1280, 860)
def signup():
    def field(name, value, error=""):
        return f'<p style="margin:18px 0 6px">{name}</p><div style="border:2px solid {RED if error else "#c9cfdb"};border-radius:8px;padding:12px">{value}</div><div style="color:{RED};font-size:18px;min-height:24px">{error}</div>'
    return f'<body style="background:#eef1f7;font-size:21px"><div style="display:flex;justify-content:space-between;background:#fff;padding:20px 40px"><b style="color:{BLUE}">Kitebox</b><span>Prices &nbsp;&nbsp; Help &nbsp;&nbsp; Log in</span></div><div style="width:520px;margin:40px auto;background:#fff;border-radius:14px;padding:32px 40px"><h2 style="margin:0">Create your account</h2>{field("Name", "Lina Osman")}{field("Email", "lina.osman@example", "This address isn&#39;t complete")}{field("Password", "&bull;" * 9)}<p>&#9745; Send me news &nbsp;&nbsp; &#9744; Remember me</p><div style="background:{GREEN};color:#fff;text-align:center;border-radius:8px;padding:14px">Start free trial</div></div>'


@picture("dashboard.png", 1920, 1080)
def dashboard():
    card = lambda t, n, d, c: f'<div style="background:#fff;border-radius:14px;padding:26px 30px;flex:1"><div style="color:#667">{t}</div><div style="font-size:50px;font-weight:700">{n}</div><div style="color:{c}">{d}</div></div>'
    menu = "".join(f'<div style="padding:16px 30px;{"background:#2f6fdb" if m == "Orders" else ""}">{m}</div>' for m in ("Home", "Orders", "Customers", "Stock", "Reports", "Settings"))
    rows = [["Order", "Customer", "Amount", "Status"], ["#8812", "Maya Lim", "RM 219.00", "Shipped"], ["#8813", "Tom Reed", "RM 48.50", "Waiting"], ["#8814", "Siti Noor", "RM 1,204.00", "Shipped"], ["#8815", "Omar Said", "RM 77.90", "Cancelled"], ["#8816", "Julia Brandt", "RM 365.20", "Waiting"], ["#8817", "Ken Mori", "RM 92.10", "Shipped"]]
    return f'<body style="background:#eef1f7;font-size:23px;display:flex"><div style="width:270px;height:1080px;background:{INK};color:#fff"><h2 style="padding:10px 30px">Storely</h2>{menu}</div><div style="flex:1;padding:36px"><div style="display:flex;justify-content:space-between"><h1 style="margin:0 0 24px">Orders</h1><span>3 new messages</span></div><div style="display:flex;gap:24px;margin-bottom:30px">{card("Sales today", "RM 2,006", "up 12%", GREEN)}{card("Open orders", "37", "down 5%", RED)}{card("Returns", "4", "same as yesterday", GREY)}</div><div style="background:#fff;padding:24px;border-radius:14px">{table(rows, "table{width:100%}td{padding:17px}")}</div></div>'


@picture("shapes.png", 1000, 700)
def shapes():
    s = "".join(f'<circle cx="{x}" cy="{y}" r="46" fill="{c}"/>' for x, y, c in ((130, 130, RED), (420, 110, BLUE), (760, 160, RED), (300, 380, GREEN), (870, 420, RED), (560, 590, BLUE), (120, 570, RED)))
    s += "".join(box(x, y, 90, 90, c) for x, y, c in ((230, 180, GREEN), (560, 250, RED), (700, 480, BLUE)))
    return svg(1000, 700, s + "".join(f'<path d="M{x} {y}l55 95h-110z" fill="{c}"/>' for x, y, c in ((450, 420, GOLD), (920, 220, BLUE), (270, 540, GOLD), (610, 60, GREEN))))


@picture("clock.jpg", 800, 800)
def clock():
    from math import cos, pi, sin
    s = f'<circle cx="400" cy="400" r="330" fill="#fff" stroke="{INK}" stroke-width="14"/>'
    for h in range(1, 13):
        s += label(400 + 275 * sin(h * pi / 6), 416 - 275 * cos(h * pi / 6), h, 46, anchor="middle")
    for m in range(60):
        s += line(400 + 315 * sin(m * pi / 30), 400 - 315 * cos(m * pi / 30), 400 + 322 * sin(m * pi / 30), 400 - 322 * cos(m * pi / 30), width=3)
    hour, minute = (4 + 35 / 60) * pi / 6, 35 * pi / 30
    s += line(400, 400, 400 + 150 * sin(hour), 400 - 150 * cos(hour), width=16, more='stroke-linecap="round"') + line(400, 400, 400 + 235 * sin(minute), 400 - 235 * cos(minute), width=9, more='stroke-linecap="round"')
    return f'<body style="background:#e7dcc8">{svg(800, 800, s + label(400, 560, "NORDEN", 24, GREY, "middle"))}'


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for name in sys.argv[1:] or PICTURES:
            width, height, draw = PICTURES[name]
            page = f"{tmp}/page.html"
            with open(page, "w") as f:
                f.write(f'<!DOCTYPE html><meta charset="utf-8"><style>*{{box-sizing:border-box}}body{{margin:0;background:#fff;color:{INK};font-family:Liberation Sans}}svg{{display:block;font-family:Liberation Sans}}</style>{draw()}')
            # Chrome picks PNG or JPEG by the name.
            subprocess.run(["google-chrome", "--headless", "--no-sandbox", "--hide-scrollbars", f"--user-data-dir={tmp}/chrome", f"--window-size={width},{height}", f"--screenshot={HERE}/{name}", "file://" + page], check=True, capture_output=True)
            print(name)
