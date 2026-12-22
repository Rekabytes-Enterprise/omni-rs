"""Hidden tests for the eval tasks. Usage: python3 tests.py TASK_ID CODE_FILE
Prints 'PASS n/n' or 'FAIL k/n' plus the first failures."""
import math, sys, traceback

def t_merge_intervals(ns):
    f = ns["merge_intervals"]
    return [
        lambda: f([]) == [],
        lambda: f([[1, 3]]) == [[1, 3]],
        lambda: [list(x) for x in f([[1, 3], [2, 6], [8, 10], [15, 18]])] == [[1, 6], [8, 10], [15, 18]],
        lambda: [list(x) for x in f([[1, 2], [2, 3]])] == [[1, 3]],
        lambda: [list(x) for x in f([[5, 7], [1, 2], [3, 4]])] == [[1, 2], [3, 4], [5, 7]],
        lambda: [list(x) for x in f([[1, 10], [2, 3], [4, 5]])] == [[1, 10]],
        lambda: [list(x) for x in f([[0, 0], [0, 0]])] == [[0, 0]],
    ]

def t_lru_cache(ns):
    C = ns["LRUCache"]
    def a():
        c = C(2); c.put(1, 1); c.put(2, 2)
        r1 = c.get(1); c.put(3, 3)
        return r1 == 1 and c.get(2) == -1 and c.get(3) == 3 and c.get(1) == 1
    def b():
        c = C(1); c.put(1, 1); c.put(2, 2)
        return c.get(1) == -1 and c.get(2) == 2
    def d():
        c = C(2); c.put(1, 1); c.put(2, 2); c.put(1, 10); c.put(3, 3)
        return c.get(1) == 10 and c.get(2) == -1
    def e():
        return C(3).get(42) == -1
    def big():
        import time
        c = C(50000); t = time.time()
        for i in range(200000):
            c.put(i, i); c.get(i - 1)
        return time.time() - t < 3.0 and c.get(199999) == 199999 and c.get(0) == -1
    return [a, b, d, e, big]

def t_parse_duration(ns):
    f = ns["parse_duration"]
    def raises(s):
        try:
            f(s)
        except ValueError:
            return True
        except Exception:
            return False
        return False
    return [
        lambda: f("1h30m") == 5400, lambda: f("45s") == 45, lambda: f("2h5s") == 7205,
        lambda: f("1h2m3s") == 3723, lambda: f("0s") == 0, lambda: f("10m") == 600,
        lambda: raises(""), lambda: raises("1m1h"), lambda: raises("h"), lambda: raises("10"),
        lambda: raises("1x"), lambda: raises("1h1h"),
    ]

def t_top_k_frequent(ns):
    f = ns["top_k_frequent"]
    w = ["i", "love", "leetcode", "i", "love", "coding"]
    w2 = ["the", "day", "is", "sunny", "the", "the", "the", "sunny", "is", "is"]
    return [
        lambda: f(w, 2) == ["i", "love"],
        lambda: f(w2, 4) == ["the", "is", "sunny", "day"],
        lambda: f(["b", "a", "c"], 2) == ["a", "b"],
        lambda: f(["x"], 5) == ["x"],
        lambda: f([], 3) == [],
    ]

def t_dijkstra(ns):
    f = ns["dijkstra"]
    g = {"A": [("B", 1), ("C", 4)], "B": [("C", 2), ("D", 5)], "C": [("D", 1)], "D": [], "E": [("A", 1)]}
    return [
        lambda: f(g, "A") == {"A": 0, "B": 1, "C": 3, "D": 4},
        lambda: f(g, "D") == {"D": 0},
        lambda: f({"A": [("B", 2)]}, "A") == {"A": 0, "B": 2},
        lambda: f({"A": [("B", 0), ("A", 3)], "B": [("A", 0)]}, "B") == {"B": 0, "A": 0},
        lambda: f({1: [(2, 7), (3, 9), (6, 14)], 2: [(1, 7), (3, 10), (4, 15)], 3: [(1, 9), (2, 10), (4, 11), (6, 2)], 4: [(2, 15), (3, 11), (5, 6)], 5: [(4, 6), (6, 9)], 6: [(1, 14), (3, 2), (5, 9)]}, 1) == {1: 0, 2: 7, 3: 9, 4: 20, 5: 20, 6: 11},
    ]

def t_roman(ns):
    a, b = ns["int_to_roman"], ns["roman_to_int"]
    return [
        lambda: a(1) == "I", lambda: a(4) == "IV", lambda: a(9) == "IX", lambda: a(58) == "LVIII",
        lambda: a(1994) == "MCMXCIV", lambda: a(3999) == "MMMCMXCIX",
        lambda: b("MCMXCIV") == 1994, lambda: b("XLII") == 42,
        lambda: all(b(a(n)) == n for n in range(1, 4000)),
    ]

def t_balanced(ns):
    f = ns["is_balanced"]
    return [
        lambda: f("") is True, lambda: f("()[]{}") is True, lambda: f("{[()]}") is True,
        lambda: f("([)]") is False, lambda: f("(((") is False, lambda: f("())") is False,
        lambda: f("a(b)c[d]{e}") is True, lambda: f("}{") is False, lambda: f("x = [1, (2, 3)]") is True,
    ]

def t_calc(ns, src):
    f = ns["evaluate"]
    def near(e, v):
        try:
            return math.isclose(f(e), v, rel_tol=1e-9, abs_tol=1e-12)
        except Exception:
            return False
    def raises(e, exc):
        try:
            f(e)
        except exc:
            return True
        except Exception:
            return False
        return False
    banned = any(w in src for w in ("eval(", "exec(", "ast.", "import ast", "sympy"))
    return [
        lambda: not banned,
        lambda: near("1 + 2 * 3", 7), lambda: near("(1 + 2) * 3", 9), lambda: near("10 / 4", 2.5),
        lambda: near("-3 + 5", 2), lambda: near("-(2 + 3) * 2", -10), lambda: near("2 * -3", -6),
        lambda: near("8 - 3 - 2", 3), lambda: near("16 / 4 / 2", 2), lambda: near(" 3.5 * 2 ", 7),
        lambda: near("((2))", 2), lambda: near("1 - -1", 2),
        lambda: raises("2 +", ValueError), lambda: raises("(1", ValueError), lambda: raises("1 2", ValueError),
        lambda: raises("1 / 0", ZeroDivisionError), lambda: raises("", ValueError),
    ]

def main():
    task, path = sys.argv[1], sys.argv[2]
    src = open(path).read()
    ns = {"__name__": "candidate"}
    try:
        exec(compile(src, path, "exec"), ns)
    except Exception as e:
        print(f"FAIL 0/1 (code does not run: {type(e).__name__}: {e})")
        return
    fn = globals()["t_" + task]
    try:
        cases = fn(ns, src) if task == "calc" else fn(ns)
    except Exception as e:
        print(f"FAIL 0/1 (missing function or class: {type(e).__name__}: {e})")
        return
    ok, fails = 0, []
    for i, c in enumerate(cases):
        try:
            r = c()
        except Exception as e:
            r = False
            fails.append(f"case {i}: {type(e).__name__}: {e}")
        else:
            if not r:
                fails.append(f"case {i}: wrong result")
        ok += bool(r)
    status = "PASS" if ok == len(cases) else "FAIL"
    print(f"{status} {ok}/{len(cases)}" + ("; " + "; ".join(fails[:3]) if fails else ""))

main()
