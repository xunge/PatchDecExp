"""Single GPU BF16 LoRA. One training unit contains two positive views, inverse and control."""
import argparse
import json
import math
import os
import random
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from common import BASE, read, pair


def unit(g, rng):
    opts = sorted(g["views"])
    i = rng.choice(opts)
    distinct = [j for j in opts if any(a["asm"] != b["asm"]
                for a, b in zip(g["views"][i], g["views"][j]))]
    j = rng.choice(distinct or opts)
    sides = [k for k, a, b in zip(("before", "after"), g["views"][i], g["views"][j])
             if a["asm"] != b["asm"]]
    return [pair(g, i, i, "forward"), pair(g, i, j, "forward"),
            pair(g, j, i, "reverse"), pair(g, i, j, rng.choice(sides or ["before"]))]


def collate(examples, tok, limit):
    xs, ys, ws, ends, locs = [], [], [], [], []
    for k, (p, target, a, b) in enumerate(examples):
        inputs = tok(p, add_special_tokens=False, return_offsets_mapping=True)
        prefix = [tok.bos_token_id] + inputs.input_ids
        resp = tok(target, add_special_tokens=False, return_offsets_mapping=True)
        seq = prefix + resp.input_ids + [tok.eos_token_id]
        if len(seq) > limit:
            raise ValueError(f"sequence length {len(seq)} exceeds {limit}, no truncation")
        xs.append(torch.tensor(seq))
        ends.append(len(prefix)-1)
        ys.append(torch.tensor([-100]*len(prefix) + resp.input_ids + [tok.eos_token_id]))
        lines = target.split("\n")
        ws.append(torch.tensor([0.]*len(prefix) + [
            4. if lines[target.count("\n", 0, start)].startswith(("+", "-")) else 1.
            for start, _ in resp.offset_mapping] + [1.]))
        labels = [-1.] * len(seq)
        start_line = 1
        line_map = {}
        for v in (a, b):
            line_map.update({start_line + int(i): 0 if k % 4 == 3 else value
                             for i, value in v["loc"].items()})
            start_line += len(v["asm"].splitlines()) + 1
        # Last token of a mapped instruction. Future context enters via prompt state only.
        last = {}
        for pos, (start, _) in enumerate(inputs.offset_mapping, 1):
            last[p.count("\n", 0, start)] = pos
        for ln, value in line_map.items():
            if ln in last:
                labels[last[ln]] = value
        locs.append(torch.tensor(labels))

    def pad(values, fill):
        return nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=fill).cuda()

    return pad(xs, tok.eos_token_id), pad(ys, -100), pad(ws, 0.), torch.tensor(ends).cuda(), pad(locs, -1.)


class Heads(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.patch = nn.Linear(dim, 128)
        self.change = nn.Linear(dim, 1)
        self.instruction = nn.Linear(dim, 128)

    def forward(self, h, ends, loc):
        ctx = self.norm(h[torch.arange(len(h)), ends].float())
        z = self.patch(ctx)
        f, x, r, n = F.normalize(z, dim=-1).view(-1, 4, 128).unbind(1)
        cos = lambda u, v: (u * v).sum(-1)
        inv = 1 - cos(f, x).mean()
        # Within-patch ranking prevents invariance from collapsing all vectors.
        direction = F.relu(0.3 + cos(x, r) - cos(f, x)).mean()
        null = F.binary_cross_entropy_with_logits(self.change(ctx).view(-1, 4),
                    z.new_tensor([1., 1., 1., 0.]).expand(len(f), -1))
        null = null + F.relu(0.3 + cos(x, n) - cos(f, x)).mean()
        mask = loc >= 0
        spatial = z.sum() * 0
        if mask.any():
            rows, cols = mask.nonzero(as_tuple=True)
            keys = self.instruction(self.norm(h[rows, cols].float()))
            scores = (keys * z[rows]).sum(-1) / math.sqrt(z.shape[-1])
            spatial = F.binary_cross_entropy_with_logits(scores, loc[mask], pos_weight=z.new_tensor(6.))
        return torch.stack([inv, direction, null, spatial])


def loss(model, heads, data, weights):
    ids, labels, w, ends, loc = data
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = base.model(input_ids=ids, use_cache=False).last_hidden_state
    # Right padding is invisible to earlier causal positions. Project supervised positions only.
    mask = labels[:, 1:] != -100
    logits = base.lm_head(h[:, :-1][mask]).float()
    ce = F.cross_entropy(logits, labels[:, 1:][mask], reduction="none")
    weight = w[:, 1:][mask]
    gen = (ce * weight).sum() / weight.sum()
    aux = heads(h, ends, loc)
    return gen + aux @ weights, torch.cat([gen[None], aux]).detach()


class Objective(nn.Module):
    def __init__(self, model, heads):
        super().__init__()
        self.model = model
        self.heads = heads

    def forward(self, data, weights):
        return loss(self.model, self.heads, data, weights)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", default=BASE)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=2, help="patches per step, four sequences each")
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weights", nargs=4, type=float, default=[.15, .15, .25, .1])
    args = p.parse_args()
    rank = int(os.getenv("LOCAL_RANK", 0))
    world = int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    if world > 1:
        torch.distributed.init_process_group("nccl")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True, device_map={"": rank})
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    heads = Heads(base.config.hidden_size).cuda()
    objective = Objective(model, heads)
    if world > 1:
        objective = nn.parallel.DistributedDataParallel(objective, device_ids=[rank],
                find_unused_parameters=True, broadcast_buffers=False)
    model.print_trainable_parameters()
    params = [v for v in model.parameters() if v.requires_grad] + list(heads.parameters())
    opt = torch.optim.AdamW(params, fused=True)
    train = list(read(args.data/"train.jsonl"))
    valid = list(read(args.data/"validation.jsonl"))
    assert train and valid
    stride = args.batch * world
    total = math.ceil(len(train)/stride)*args.epochs
    weights = torch.tensor(args.weights, device="cuda")
    args.out.mkdir(exist_ok=True, parents=True)
    if rank == 0:
        (args.out/"run.json").write_text(json.dumps(dict(vars(args), world=world), default=str, indent=2))
    step, best = 0, float("inf")
    for epoch in range(args.epochs):
        rng.shuffle(train)
        model.train()
        # Shuffle buckets of similar length to bound padding. Same ordering on both ranks.
        ordered = sorted(train, key=lambda g: max(len(v["asm"]) for ab in g["views"].values() for v in ab))
        batches = [ordered[i:i+stride] for i in range(0, len(train), stride)]
        rng.shuffle(batches)
        sampler = random.Random(args.seed + epoch * world + rank)
        for batch in batches:
            local = (batch * stride)[rank:stride:world] if len(batch) < stride else batch[rank::world]
            examples = [e for g in local for e in unit(g, sampler)]
            step += 1
            opt.param_groups[0]["lr"] = args.lr * min(1., step/max(1, total*.05)) * (1-.8*(step-1)/total)
            opt.zero_grad(set_to_none=True)
            value, metrics = objective(collate(examples, tok, args.limit), weights)
            value.backward()
            nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            if rank == 0 and (step == 1 or step % 10 == 0 or step == total):
                print(step, "/", total, "gen inv dir null loc", metrics.tolist(), flush=True)
        model.eval()
        with torch.no_grad():
            fixed = random.Random(args.seed)
            scores = [loss(model, heads, collate(unit(g, fixed), tok, args.limit), weights)[1] for g in valid]
            val = torch.stack(scores).mean(0).tolist()
            print("epoch", epoch+1, "validation", val, "peak_GB", torch.cuda.max_memory_allocated()/1e9, flush=True)
        if rank == 0 and val[0] < best:
            best = val[0]
            model.save_pretrained(args.out, safe_serialization=True)
            torch.save(heads.state_dict(), args.out/"heads.pt")
            (args.out/"best.json").write_text(json.dumps(dict(epoch=epoch+1, validation=val)))
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
