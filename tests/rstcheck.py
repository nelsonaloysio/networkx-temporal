"""Run doctest-style `>>>` blocks in .rst files and diff actual vs documented output.

Usage: python rstcheck.py FILE.rst [--skip-pattern REGEX ...]
"""
import ast, contextlib, io, re, sys, traceback

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

matplotlib.use("Agg")


def parse_blocks(path):
    lines = open(path).read().splitlines()
    blocks, i = [], 0
    while i < len(lines):
        m = re.match(r"^(\s*)\.\. code-block::\s*(\w+)", lines[i])
        if not m:
            i += 1
            continue
        lang, start = m.group(2), i + 1
        i += 1
        # Skip options and blank lines; collect indented body.
        body = []
        while i < len(lines) and (not lines[i].strip() or lines[i].startswith(m.group(1) + " ")):
            body.append(lines[i])
            i += 1
        if lang != "python" or not any(l.strip().startswith(">>>") for l in body):
            continue
        indent = min(len(l) - len(l.lstrip()) for l in body if l.strip())
        body = [l[indent:] for l in body]
        stmts, out = [], []
        for l in body:
            if l.startswith(">>>"):
                stmts.append([l[4:] if len(l) > 3 else ""])
            elif l.startswith("..."):
                stmts[-1].append(l[4:] if len(l) > 3 else "")
            elif l.strip() and not l.lstrip().startswith(":"):
                out.append(l.rstrip())
        blocks.append((start, ["\n".join(s) for s in stmts], out))
    return blocks


def norm(lines):
    text = re.sub(r"(object )?at 0x[0-9a-f]+", "at 0x", " ".join(lines))
    return re.sub(r"\s+", "", text)


def run(path, skip=()):
    ns, bad = {}, 0
    for lineno, stmts, expected in parse_blocks(path):
        src = "\n".join(stmts)
        if any(re.search(p, src) for p in skip):
            print(f"--- {path}:{lineno} SKIPPED")
            continue
        buf = io.StringIO()
        err = None
        with contextlib.redirect_stdout(buf):
            last = max((j for j, x in enumerate(stmts) if x.strip() and not x.strip().startswith('#')), default=-1)
            for j, s in enumerate(stmts):
                if not s.strip():
                    continue
                try:
                    tree = ast.parse(s + "\n")
                    # Echo only a lone top-level expression (as the docs assume).
                    if j == last and len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
                        v = eval(compile(ast.Expression(tree.body[0].value), "<rst>", "eval"), ns)
                        # Suppress echo of figures/artists (docs show images instead).
                        if v is not None and not isinstance(v, Figure) \
                                and not type(v).__module__.startswith("matplotlib") \
                                and not (isinstance(v, list) and v and type(v[0]).__module__.startswith("matplotlib")):
                            print(repr(v))
                    else:
                        exec(compile(tree, "<rst>", "exec"), ns)
                except Exception:
                    err = traceback.format_exc(limit=2)
                    break
        plt.close("all")
        actual = [l.rstrip() for l in buf.getvalue().splitlines() if l.strip()]
        if err:
            bad += 1
            print(f"--- {path}:{lineno} ERROR\n{err}")
        elif norm(actual) != norm(expected):
            bad += 1
            print(f"--- {path}:{lineno} MISMATCH")
            print("  expected:"); [print("    " + l) for l in expected]
            print("  actual:");   [print("    " + l) for l in actual]
    print(f"=== {path}: {bad} problem block(s)")


if __name__ == "__main__":
    args = sys.argv[1:]
    skip = [args[i + 1] for i, a in enumerate(args) if a == "--skip-pattern"]
    files = [a for i, a in enumerate(args) if a != "--skip-pattern" and (i == 0 or args[i - 1] != "--skip-pattern")]
    for f in files:
        run(f, skip)
