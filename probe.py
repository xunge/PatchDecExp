# In-memory backward/update probe. V1 files are opened read-only.
import sys, random, json
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path('../PatchDecCodex').resolve()))
import train as t
import torch
from peft import PeftModel
from common import BASE, read
from transformers import AutoTokenizer, AutoModelForCausalLM
root=Path('../PatchDecCodex')
torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained(BASE)
base=AutoModelForCausalLM.from_pretrained(BASE,device_map={'':0},torch_dtype=torch.bfloat16,attn_implementation='sdpa')
model=PeftModel.from_pretrained(base,root/'runs/expanded',is_trainable=True)
heads=t.Heads(base.config.hidden_size).cuda()
heads.load_state_dict(torch.load(root/'runs/expanded/heads.pt',weights_only=True))
rng=random.Random(2)
examples=[e for g in list(read(root/'data/train.jsonl'))[:2] for e in t.unit(g,rng)]
data=t.collate(examples,tok,4096)
ids,labels,w,ends,loc=data
for i,(_,target,*_) in enumerate(examples):
    assert labels[i,:ends[i]+1].eq(-100).all()
    assert torch.equal(ids[i][labels[i]!=-100],labels[i][labels[i]!=-100])
    assert labels[i][labels[i]!=-100][-1]==tok.eos_token_id
    assert target==tok.decode(labels[i][labels[i]!=-100][:-1])
model.train()
weights=torch.tensor([.15,.15,.25,.1],device='cuda')
loss,metrics=t.loss(model,heads,data,weights)
pars=[p for p in model.parameters() if p.requires_grad]
hp=list(heads.parameters())
opt=torch.optim.AdamW(pars+hp,lr=1e-4,fused=True)
init=[p.detach().clone() for p in pars+hp]
loss.backward()
def norm(xs):return sum((x.float().norm()**2 for x in xs)).sqrt().item()
out=dict(modules=len(pars)//2,loss=loss.item(),metrics=metrics.tolist(),lora_grad=norm([p.grad for p in pars]),head_grad=norm([p.grad for p in hp]))
opt.step()
out.update(lora_delta=norm([a-b for a,b in zip(pars,init)]),head_delta=norm([a-b for a,b in zip(hp,init[len(pars):])]))
with torch.no_grad():
    for p,q in zip(pars+hp,init):p.copy_(q)
    model.eval()
    h=base.model(ids,use_cache=False).last_hidden_state[torch.arange(len(ids)),ends]
    z=torch.nn.functional.normalize(heads.patch(heads.norm(h.float())),dim=-1)
    out['cos_positives']=(z[::4]*z[1::4]).sum(-1).tolist()
    out['cos_reverse']=(z[::4]*z[2::4]).sum(-1).tolist()
    out['cos_unrelated']=(z[0]@z[4]).item()
    first=base.lm_head(h).float()
    merged=model.merge_and_unload()
    after=merged.lm_head(merged.model(ids,use_cache=False).last_hidden_state[torch.arange(len(ids)),ends]).float()
    out['merge_first_token_agree']=first.argmax(1).eq(after.argmax(1)).float().mean().item()
    out['max_logit_shift']=(after-first).abs().max().item()
print(out)
json.dump(out,open('reports/probe.json','w'),indent=2)
