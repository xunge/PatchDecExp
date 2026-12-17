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

from common import SIDES, read, encode, decode, pair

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
    if sum(s.startswith(("+", "-")) for s in target.splitlines()) > 4:
        raise ValueError("noisy")
    return dict(id=d["patch_id"], project=d["project"], src=src, views=views,
                origin={r["optimization"]: [r["provenance"]["source_jsonl"],
                        r["provenance"]["source_line"], r["sample_id"]] for r in rows})


def dwarf(d, side, asm):
    obj = Path(d["metadata"]["object_" + side])
    rec = d["assembly_records"][side]
    if not obj.is_file() or rec["quality"]["function_section"] != ".text":
        return {}
    if hashlib.sha256(obj.read_bytes()).hexdigest() != rec["object_sha256"]:
        return {}
    records = rec["model"]["records"]
    lines = [(i, x.split()[0]) for i, x in enumerate(asm.splitlines())
             if x and not x.startswith("#") and not x.endswith(":")]
    if not records or len(lines) != len(records) or any(
            not r["slots"] or r["slots"][0].split()[0] != op for (_, op), r in zip(lines, records)):
        return {}
    proc = subprocess.run(["addr2line", "-j", ".text", "-e", str(obj)],
                          input="".join(hex(r["offset"]) + "\n" for r in records),
                          capture_output=True, text=True, timeout=10, errors="replace")
    changes = set()
    ix = 1 if side == "before" else 3
    matcher = difflib.SequenceMatcher(None, *(d["source_" + s].splitlines() for s in SIDES), autojunk=False)
    for op in matcher.get_opcodes():
        if op[0] != "equal":
            changes.update(range(op[ix], op[ix+1]))
    loc = {}
    for (i, _), addr in zip(lines, proc.stdout.splitlines()):
        file, _, line = addr.rpartition(":")
        if not ("/" + file).endswith("/" + d["file_" + side]) or not re.match(r"\d+", line):
            continue
        n = int(line.split()[0]) - d["line_" + side]
        if 0 <= n <= d["end_line_" + side] - d["line_" + side]:
            loc[str(i)] = int(n in changes)
    return loc


def annotate(groups):
    files = collections.defaultdict(dict)
    for g in groups:
        for opt, (path, n, sid) in g["origin"].items():
            files[path][n] = (g, opt, sid)
    for path, wanted in files.items():
        with open(path, "rb") as f:
            for n, line in enumerate(f, 1):
                if n not in wanted:
                    continue
                g, opt, sid = wanted.pop(n)
                d = json.loads(line)
                assert d["sample_id"] == sid and d["patch_id"] == g["id"]
                for side, view in zip(SIDES, g["views"][opt]):
                    loc = dwarf(d, side, view["asm"])
                    view["loc"] = loc
                    stats["mapped"] += len(loc)
                    stats["positive"] += sum(loc.values())
                if not wanted:
                    break
        assert not wanted


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--chars", type=int, default=1700)
    p.add_argument("--dwarf", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    groups, projects, seen, bad = {}, {}, {}, set()
    for split in ("test", "validation", "train"):
        by_id = collections.defaultdict(dict)
        for root in args.roots:
            for d in read(root / (split + ".jsonl")):
                if d["filter_metrics"]["max_source_lines"] > 30 or d["filter_metrics"]["raw_changed_lines"] > 4:
                    continue
                pid, opt = d["patch_id"], d["optimization"]
                if projects.setdefault(d["project"], split) != split:
                    stats["project_overlap_rows"] += 1
                    continue
                if opt in by_id[pid] and by_id[pid][opt]["sample_id"] != d["sample_id"]:
                    bad.add(pid)
                by_id[pid][opt] = d
        for pid, data in by_id.items():
            if sorted(data) != OPT:
                stats["incomplete"] += 1
                continue
            try:
                g = canonical([data[o] for o in OPT])
            except ValueError as e:
                stats[str(e)] += 1
                continue
            if max(len(x["asm"]) for ab in g["views"].values() for x in ab) > args.chars:
                stats["long"] += 1
                continue
            groups[pid] = (split, g)
            # Include both directions and all same-source cases, also i == j.
            for i, j in itertools.product(OPT, repeat=2):
                for kind in ("forward", "reverse", "before", "after"):
                    x, y, *_ = pair(g, i, j, kind)
                    key = hashlib.sha256(x.encode()).digest()
                    other, label = seen.setdefault(key, (pid, y))
                    if other != pid or label != y:
                        bad.update((pid, other))
    stats["quarantined_groups"] = len(bad)
    (args.out / "quarantine.json").write_text(json.dumps(sorted(bad)))
    for split in ("train", "validation", "test"):
        selected = [g for pid, (s, g) in sorted(groups.items()) if pid not in bad and s == split]
        random.Random(42).shuffle(selected)
        if args.limit:
            selected = selected[:args.limit]
        if args.dwarf and split == "train":
            annotate(selected)
        stats[split] = len(selected)
        with (args.out / (split + ".jsonl")).open("w") as f:
            for g in selected:
                print(json.dumps(g, ensure_ascii=False), file=f)
        print(split, len(selected), flush=True)
    print(stats)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
