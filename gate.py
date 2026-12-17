"""Optional fixed-threshold abstention. Never fabricate an unchanged C function."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from common import BASE, read
from train import Heads
from evaluate import requests, edits, score


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--base", default=BASE)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--matrix", action="store_true")
    p.add_argument("--asm", type=Path, nargs=2)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True,
            device_map={"": 0}, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    heads = Heads(model.config.hidden_size)
    heads.load_state_dict(torch.load(args.adapter/"heads.pt", weights_only=True, map_location="cpu"))
    heads.cuda().eval()
    net = PeftModel.from_pretrained(model, args.adapter).eval().get_base_model().model
    key = lambda r: (r.get("id"), r.get("kind"), r.get("opt"))
    prompts = {key(r):r["prompt"] for r in requests(args)}
    rows = list(read(args.predictions/"predictions.jsonl"))
    assert len(rows) == len(prompts) and {key(r) for r in rows} == set(prompts)
    unique = sorted(set(prompts.values()), key=len)
    scores = {}
    for start in range(0, len(unique), args.batch):
        batch = unique[start:start+args.batch]
        inputs = [torch.tensor([tok.bos_token_id]+tok.encode(x, add_special_tokens=False)) for x in batch]
        ids = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=tok.eos_token_id).cuda()
        h = net(input_ids=ids, use_cache=False).last_hidden_state
        last = h[torch.arange(len(batch)), [len(x)-1 for x in inputs]]
        prob = heads.change(heads.norm(last.float())).sigmoid().flatten()
        scores.update(zip(batch, prob.tolist()))
    with (args.predictions/"gate.jsonl").open("w") as f:
        for r in rows:
            prob = scores[prompts[key(r)]]
            r["accept"] = prob >= 0.5 and r["valid"] and bool(edits(r["text"]))
            print(json.dumps(dict(id=key(r), change_score=prob, accept_edits=r["accept"])), file=f)
    if args.asm:
        print("accept edits:", rows[0]["accept"])
        return
    summary = {}
    for name, kinds in [("null", ("before","after")), ("positive", ("forward",)), ("reverse", ("reverse",))]:
        sub = [r for r in rows if r["kind"] in kinds]
        gated = [dict(r, valid=r["accept"]) for r in sub]
        summary[name] = dict(n=len(sub), raw=score(sub)["reported_change"],
                             accepted=sum(r["accept"] for r in sub),
                             retained_exact=sum(r["accept"] and edits(r["gold"]) == edits(r["text"]) for r in sub),
                             f1_with_abstentions=score(gated)["signed_token_f1"])
    print(summary)
    (args.predictions/"gate.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
