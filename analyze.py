"""Post-process prediction logs. Never execute generated code."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
from common import read, decode, localize
from evaluate import edits, tokens, score


def applies(r):
    """Can predicted hunks be uniquely applied to reference before via adjacent anchors?"""
    if not r["valid"]:
        return False
    before, after = decode(r["gold"])
    current = before.splitlines()
    lines = r["text"].splitlines()
    i = cursor = 0
    while i < len(lines):
        if lines[i][0] == " ":
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j][0] != " ":
            j += 1
        old = [x[1:] for x in lines[i:j] if x[0] == "-"]
        new = [x[1:] for x in lines[i:j] if x[0] == "+"]
        matches = [k for k in range(cursor, len(current)-len(old)+1)
                   if current[k:k+len(old)] == old
                   and (not i or (k and current[k-1] == lines[i-1][1:]))
                   and (j == len(lines) or (k+len(old) < len(current)
                        and current[k+len(old)] == lines[j][1:]))]
        if len(matches) != 1:
            return False
        start = matches[0]
        current[start:start+len(old)] = new
        cursor = start + len(new)
        i = j
    return current == after.splitlines()


def signature(r, reverse=False):
    if not r["valid"]:
        return None
    a, b = decode(r["text"])
    from common import encode
    edit = "\n".join(edits(encode(b, a) if reverse else encode(a, b)))
    return localize(edit, "")[0]


def summarize(rows):
    groups = defaultdict(list)
    reverse = {}
    projects = defaultdict(list)
    counts = Counter()
    controls = []
    for r in rows:
        if r["kind"] == "reverse":
            reverse[r["id"]] = r
        elif r["kind"] != "forward":
            controls.append(r)
        else:
            groups[r["id"]].append(r)
            projects[r["project"]].append(r)
            gold = tokens(edits(r["gold"]))
            pred = tokens(edits(r["text"])) if r["valid"] else Counter()
            counts["reference"] += sum(gold.values())
            counts["predicted"] += sum(pred.values())
            counts["matched"] += sum((gold & pred).values())
            counts["applicable"] += applies(r)
            counts["pairs"] += 1
    for pid, group in groups.items():
        signs = {signature(r) for r in group}
        counts["consistent_nonempty"] += len(signs) == 1 and bool(next(iter(signs)))
        fwd = next(r for r in group if r["opt"] == "O0O3")
        counts["reverse_consistent_nonempty"] += bool(signature(fwd)) and signature(fwd) == signature(reverse[pid], True)
    prec = counts["matched"]/max(counts["predicted"], 1)
    recall = counts["matched"]/max(counts["reference"], 1)
    return dict(counts=counts, patches=len(groups), precision=prec, recall=recall,
                spurious_rate=1-prec if counts["predicted"] else None,
                null=score(controls), by_project={k: score(v) for k, v in projects.items()},
                macro_project_f1=sum(score(v)["signed_token_f1"] for v in projects.values())/len(projects))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    for folder in p.parse_args().folders:
        result = summarize(read(folder/"predictions.jsonl"))
        print(folder, result)
        (folder/"analysis.json").write_text(json.dumps(result, indent=2))
