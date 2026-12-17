"""Build complete multi-view groups, exclude conflicts before sampling."""
import argparse
import collections
import difflib
import hashlib
import itertools
import json
import random
import re
import subprocess
from pathlib import Path

from legacy import SIDES, read, encode, decode, pair

OPT = ["O0", "O1", "O2", "O3"]
ALIAS = re.compile(r"\b(func|global)(\d+)\b")
TOKEN = re.compile(r"""(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")|\b(?:func|global)\d+\b""")
stats = collections.Counter()


def rewrite(text, table):
    return TOKEN.sub(lambda m: table.get(m[0], m[0]), text)


def canonical(rows):
    # Binary identities are collected separately. Source-only aliases never
    # allocate indices in the observed namespace.
    names = collections.defaultdict(set)
    unseen = collections.defaultdict(set)
    for d in rows:
        for side in SIDES:
            audit = d["symbol_alignment_audit"]
            for sym, alias in audit["binary"][side].items():
                m = ALIAS.fullmatch(alias)
                if m and alias != "func0":
                    names[m[1]].add(sym)
            for e in audit["source"][side]["edits"]:
                m = ALIAS.fullmatch(e["new"])
                if m and e["new"] != "func0":
                    unseen[m[1]].add(e["original"])
    ids = {}
    for k in ("func", "global"):
        for n, sym in enumerate(sorted(names[k]) + sorted(unseen[k] - names[k]), int(k == "func")):
            ids[k, sym] = k + str(n)
    views, sources, raw = {}, set(), set()
    for d in rows:
        src, ab = [], []
        raw.add(tuple(d["source_" + s] for s in SIDES))
        for s in SIDES:
            audit = d["symbol_alignment_audit"]
            table = {}
            for sym, alias in audit["binary"][s].items():
                m = ALIAS.fullmatch(alias)
                if m and alias != "func0":
                    table[alias] = ids[m[1], sym]
            asm = rewrite(d["assembly_normalized_" + s], table)
            for e in audit["source"][s]["edits"]:
                m = ALIAS.fullmatch(e["new"])
                if m and e["new"] != "func0":
                    key = e["new"]
                    if table.setdefault(key, ids[m[1], e["original"]]) != ids[m[1], e["original"]]:
                        raise ValueError("alias_collision")
            src.append(rewrite(d["source_normalized_" + s], table).rstrip("\n"))
            ab.append(dict(asm="\n".join(x.strip() for x in asm.splitlines()), loc={}))
        sources.add(tuple(src))
        views[d["optimization"]] = ab
    if len(raw) != 1 or len(sources) != 1:
        raise ValueError("inconsistent")
    src = sources.pop()
    target = encode(*src)
    if decode(target) != src or src[0] == src[1]:
        raise ValueError("roundtrip")
    return dict(id=d["patch_id"], project=d["project"], src=src, views=views,
                origin={r["optimization"]: [r["provenance"]["source_jsonl"],
                        r["provenance"]["source_line"], r["sample_id"]] for r in rows})


