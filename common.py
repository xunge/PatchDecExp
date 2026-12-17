"""Lossless, line-prefixed paired C representation. Inputs use v14 object syntax."""
import difflib
import json
import re
from pathlib import Path

BASE = "/home/jiang/share/model/deepseek-coder-1.3b-base"
SIDES = ("before", "after")


def read(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def encode(a, b):
    out = []
    x, y = a.splitlines(), b.splitlines()
    for op, i, j, k, l in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
        if op == "equal":
            out.extend(" " + s for s in x[i:j])
        else:
            out.extend("-" + s for s in x[i:j])
            out.extend("+" + s for s in y[k:l])
    return "\n".join(out)


def decode(text):
    lines = text.splitlines()
    if not lines or any(not s or s[0] not in " +-" for s in lines):
        raise ValueError("invalid edit stream")
    return tuple("\n".join(s[1:] for s in lines if s[0] != skip) for skip in "+-")


def prompt(x, y):
    return f"ASM-\n{x}\nASM+\n{y}\nC diff:\n"


def localize(x, y, *sources):
    # Only the two visible assemblies can allocate input aliases.
    names = {"func0": "func0"}
    next_id = {"func": 1, "global": 0}

    def rename(m):
        k = m[1]
        if k is None:
            return m[0]
        if m[0] not in names:
            names[m[0]] = k + str(next_id[k])
            next_id[k] += 1
        return names[m[0]]

    return [SYMBOL.sub(rename, s) for s in (x, y, *sources)]


SYMBOL = re.compile(r"""(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")|\b(func|global)\d+\b""")


def pair(g, i, j, kind):
    u, v = {"forward": (0, 1), "reverse": (1, 0),
            "before": (0, 0), "after": (1, 1)}[kind]
    a, b = g["views"][i][u], g["views"][j][v]
    x, y, before, after = localize(a["asm"], b["asm"], g["src"][u], g["src"][v])
    return prompt(x, y), encode(before, after), a, b
