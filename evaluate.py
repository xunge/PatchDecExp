"""Greedy inference and held-out patch evaluation. No source or debug info in prompts."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from common import BASE, read, pair, decode, prompt, localize


def requests(args):
    if args.asm:
        a, b = ("\n".join(x.strip() for x in p.read_text().splitlines()) for p in args.asm)
        yield dict(prompt=prompt(*localize(a, b)))
        return
    for n, g in enumerate(read(args.data/"test.jsonl")):
        if args.limit and n >= args.limit:
            break
        opts = sorted(g["views"])
        combos = list(itertools.product(opts, repeat=2)) if args.matrix else [("O0","O0"), ("O0","O3")]
        for kind, i, j in ([("forward", *c) for c in combos] +
                            [("reverse", "O3", "O0"), ("before", "O0", "O3"), ("after", "O0", "O3")]):
            x, y, a, b = pair(g, i, j, kind)
            if kind in ("before", "after") and a["asm"] == b["asm"]:
                continue
            yield dict(id=g["id"], project=g["project"], kind=kind, opt=i+j, prompt=x, gold=y)


def edits(text):
    return [x for x in text.splitlines() if x.startswith(("+", "-"))]


def tokens(lines):
    return Counter((s[0], t) for s in lines for t in re.findall(
        r"\w+|==|!=|<=|>=|->|&&|\|\||\+\+|--|[^\s]", s[1:]))


def score(rows):
    counts = Counter()
    for r in rows:
        counts["n"] += 1
        gold = edits(r["gold"])
        counts["reference_tokens"] += sum(tokens(gold).values())
        if not r["valid"]:
            continue
        counts["valid"] += 1
        pred = edits(r["text"])
        counts["exact_edits"] += int(gold == pred)
        counts["exact_both"] += int(decode(r["gold"]) == decode(r["text"]))
        counts["reported_change"] += bool(pred)
        counts["predicted_tokens"] += sum(tokens(pred).values())
        counts["overlap"] += sum((tokens(pred) & tokens(gold)).values())
    n = counts["n"]
    return dict(n=n, valid=counts["valid"], exact_edits=counts["exact_edits"],
                exact_both=counts["exact_both"], reported_change=counts["reported_change"],
                signed_token_f1=2*counts["overlap"]/max(1, counts["reference_tokens"]+counts["predicted_tokens"]))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path)
    p.add_argument("--base", default=BASE)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--limit", type=int)
    p.add_argument("--matrix", action="store_true")
    p.add_argument("--asm", type=Path, nargs=2)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side="left")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, device_map={"":0},
            torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    rows = sorted(requests(args), key=lambda r: len(r["prompt"]))
    # Repeated O1/O2/O3 assemblies often produce exactly the same pair.
    unique = defaultdict(list)
    for r in rows:
        unique[r.pop("prompt")].append(r)
    prompts = list(unique)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"predictions.jsonl").open("w") as f:
        for n in range(0, len(prompts), args.batch):
            batch = prompts[n:n+args.batch]
            ids = [[tok.bos_token_id] + tok.encode(q, add_special_tokens=False) for q in batch]
            inputs = tok.pad({"input_ids":ids}, padding=True, return_tensors="pt").to("cuda")
            output = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new,
                                    pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            for q, seq in zip(batch, output[:, inputs.input_ids.shape[1]:].tolist()):
                r = unique[q][0]
                complete = tok.eos_token_id in seq
                text = tok.decode(seq[:seq.index(tok.eos_token_id)] if complete else seq,
                                  clean_up_tokenization_spaces=False)
                r.update(text=text, valid=False, complete=complete)
                try:
                    a, b = decode(text)
                    r["valid"] = complete and bool(a.strip() and b.strip())
                except ValueError:
                    pass
                for item in unique[q]:
                    item.update(text=text, valid=r["valid"], complete=complete)
                    print(json.dumps(item, ensure_ascii=False), file=f, flush=True)
                if args.asm:
                    if not r["valid"]:
                        raise ValueError("incomplete or malformed output; inspect predictions.jsonl")
                    for file, value in (("before.c", a), ("after.c", b), ("shared.diff", text)):
                        (args.out/file).write_text(value + "\n")
                    return
            print(n+len(batch), "/", len(prompts), flush=True)
    subsets = defaultdict(list)
    grouped = defaultdict(list)
    for r in rows:
        k = r["kind"]
        if k == "forward":
            grouped[r["id"]].append(r)
            subsets[r["opt"]].append(r)
            subsets["same" if r["opt"][:2] == r["opt"][2:] else "cross"].append(r)
        else:
            subsets["reverse" if k == "reverse" else "null"].append(r)
    summary = {k: score(v) for k, v in subsets.items()}
    summary["all_views_exact_edits"] = sum(all(r["valid"] and edits(r["text"]) == edits(r["gold"])
                                        for r in group) for group in grouped.values())
    summary["patches"] = len(grouped)
    print(summary)
    (args.out/"metrics.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
