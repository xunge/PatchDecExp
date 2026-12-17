"""Single-GPU Causal LM, fp32 master weights for full FT, BF16 compute."""
import argparse, math, random, time, os, shutil, subprocess
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig,get_peft_model,PeftModel
from formats import *

def target_weights(text, offsets, scale):
    # Fractional attribution if a BPE token spans both marked and unmarked lines.
    pre=[0]
    for line in text.splitlines(True):
        delta=int(line.startswith(('+','-')))
        for _ in line:pre.append(pre[-1]+delta)
    return [1+(scale-1)*(pre[b]-pre[a])/max(1,b-a) for a,b in offsets]

def tokenize(tok,p,t,scale=1):
    ids=[tok.bos_token_id]+tok.encode(p,add_special_tokens=False)
    r=tok(t,add_special_tokens=False,return_offsets_mapping=True)
    w=target_weights(t,r.offset_mapping,scale)
    assert len(w)==len(r.input_ids)
    return ids+r.input_ids+[tok.eos_token_id],len(ids),w+[1.]

def candidates(c):
    if c.get('mini'):
        return list(read('data/mini.jsonl'))
    groups=list(read('data/train.jsonl'))
    rng=random.Random(c['seed'])
    rng.shuffle(groups)
    result=[]
    for epoch in range(c.get('passes',1)):
        for g in groups:
            choices=g['choices']
            same=[t for t in choices if t[0]==t[1] and t[2]=='f']
            cross=[t for t in choices if t[0]!=t[1] and t[2]=='f']
            # Keep positive choice stream independent of the control rate.
            use_cross=rng.random()<c.get('cross',.55)
            pool=(cross if use_cross and cross else same) or cross
            if not pool or (not c.get('cross',.55) and not same):continue
            hi=[t for t in pool if 'O0' not in t]
            i,j,k=rng.choice(hi if rng.random()<c.get('high',0) and hi else pool)
            if rng.random()<c.get('reverse',0) and [j,i,'r'] in choices:i,j,k=j,i,'r'
            result.append(sample(g,i,j,k))
        rng.shuffle(groups)
    # Match controls to positives with the same ordered optimization pair and similar length.
    count=round(len(result)*c['null']/(1-c['null']))
    if count:
        idx={g['id']:g for g in groups}
        tmp=[]
        for s in result:
            i,j=s['opt'][:2],s['opt'][2:]
            if i==j:continue
            g=idx[s['id']]
            opts=[sample(g,i,j,k) for k in ('a','b') if [i,j,k] in g['choices']]
            size=lambda r:len(r['x'])+len(r['y'])
            if opts:
                best=min(opts,key=lambda r:abs(size(r)-size(s)))
                if c.get('quota'):
                    tmp.extend(r for r in opts if .67<=size(r)/size(s)<=1.5)
                elif .67<=size(best)/size(s)<=1.5:tmp.append(best)
        rng.shuffle(tmp)
        result+=tmp if c.get('quota') else tmp[:count]
    rng.shuffle(result)
    return result

def batches(c,tok):
    examples=candidates(c)
    rng=random.Random(c['seed'])
    items=[]
    seen=set()
    rejected=0
    for n,r in enumerate(examples):
        task=c['task']
        if c.get('mix') and r['kind'] in ('f','r') and int(digest(r['id'])[:8],16)%4==0:
            task='B1'
        for p,t in render(r,task):
            key=digest(p)
            if not c.get('mini') and key in seen:continue
            item=tokenize(tok,p,t,c['weight'] if task in ('B2','B5') else 1)
            if len(item[0])>c['context']:
                rejected+=1
                continue
            seen.add(key)
            items.append((*item,r['id'],r['kind'],r['opt']))
        if not c.get('mini') and sum_tokens_exceeded(n,items,c):
            if not c.get('quota') or not c['null']:break
            controls=sum(x[4] in ('a','b') for x in items)
            if min(controls/c['null'],(len(items)-controls)/(1-c['null']))>c['tokens']*1.25*len(items)/sum(len(x[0]) for x in items):break
    if not items:raise RuntimeError("no train examples")
    print('eligible',len(items),'too long',rejected,flush=True)
    budget=c.get('tokens',0)
    done=0
    if c.get('quota'):
        # Use only length-qualified, distinct pairs. Enforce the quota after every
        # optimizer step. Sort each class independently for length-matched batches.
        pos=[x for x in items if x[4] in ('f','r')]
        neg=[x for x in items if x[4] in ('a','b')]
        ratio=c['null']
        assert not ratio or neg
        count=0
        while True:
            rng.shuffle(pos)
            rng.shuffle(neg)
            n=min(int(len(pos)/(1-ratio)),int(len(neg)/ratio) if ratio else len(pos))
            n-=n%c['batch']
            if n<=0:raise ValueError('not enough distinct examples for batch')
            q=round((count+n)*ratio)-round(count*ratio)
            positive=sorted(pos[:n-q],key=lambda x:len(x[0]))
            controls=sorted(neg[:q],key=lambda x:len(x[0]))
            chunks=[]
            for i in range(0,n,c['batch']):
                j=i+c['batch']
                a=round((count+i)*ratio)-round(count*ratio)
                b=round((count+j)*ratio)-round(count*ratio)
                chunks.append(sorted(positive[i-a:j-b]+controls[a:b],key=lambda x:len(x[0])))
            rng.shuffle(chunks)
            for chunk in chunks:
                yield chunk
                done+=sum(len(x[0]) for x in chunk)
                count+=len(chunk)
                if done>=budget:return
            if not c.get('repeat'):return
    while True:
        rng.shuffle(items)
        ordered=sorted(items,key=lambda a:len(a[0]))
        chunks=[]
        for start in range(0,len(items),c['batch']):
            chunk=ordered[start:start+c['batch']]
            chunks.append(chunk)
        rng.shuffle(chunks)
        for batch in chunks:
            yield batch
            done+=sum(len(x[0]) for x in batch)
            if budget and done>=budget:return
        if not c.get('mini') and not c.get('repeat',False):return

def sum_tokens_exceeded(n,items,c):
    return n%128==127 and c.get('tokens') and sum(len(x[0]) for x in items)>c['tokens']*1.12

def microbatches(chunk,cap):
    out=[]
    for item in chunk:
        if out and (len(out)+1)*len(item[0])>cap:
            yield out
            out=[]
        out.append(item)
    if out:yield out

def batch_loss(base,part,total,pad):
    lengths=[len(x[0]) for x in part]
    x=torch.nn.utils.rnn.pad_sequence([torch.tensor(e[0]) for e in part],batch_first=True,padding_value=pad).cuda()
    # Right padding lies after the last supervised token. Index each next-token prediction once.
    ix=[(j,k) for j,e in enumerate(part) for k in range(e[1]-1,len(e[0])-1)]
    row,col=torch.tensor(ix,device='cuda').T
    w=torch.tensor([v for e in part for v in e[2]],device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=base.model(input_ids=x,use_cache=False).last_hidden_state
        logits=base.lm_head(h[row,col])
        ce=F.cross_entropy(logits,x[row,col+1],reduction='none')
        loss=(ce*w).sum()/total
    loss.backward()
    return loss.detach()

def train(c,out):
    t0=time.monotonic()
    torch.manual_seed(c['seed'])
    tok=AutoTokenizer.from_pretrained(c['base'],local_files_only=True)
    rank=c['rank']
    base=AutoModelForCausalLM.from_pretrained(c.get('init') or c['base'],local_files_only=True,
          torch_dtype=torch.bfloat16 if rank else torch.float32,device_map={'':0},attn_implementation='sdpa')
    if c.get('gc'):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model=get_peft_model(base,LoraConfig(r=rank,lora_alpha=rank*2,task_type='CAUSAL_LM',
          target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])) if rank else base
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=c['lr'],fused=True,weight_decay=.01)
    step=nt=ns=nx=0
    ids=set()
    from collections import Counter
    counts=Counter()
    iterator=batches(c,tok)
    started=None
    losses=[]
    for chunk in iterator:
        if started is None:started=time.monotonic()
        step+=1
        progress=max((step-1)/c['steps'],nt/max(1,c.get('tokens',0)) if c.get('tokens') else 0)
        lr=c['lr']*min(1.,step/5)*(.15+.85*(1+math.cos(math.pi*progress))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss=torch.zeros((),device='cuda')
        total=sum(sum(e[2]) for e in chunk)
        for part in microbatches(chunk,c['micro']):
            loss+=batch_loss(base,part,total,tok.eos_token_id)
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        nt+=sum(len(e[0]) for e in chunk)
        ns+=sum(len(e[2]) for e in chunk)
        nx+=len(chunk)
        ids.update(e[3] for e in chunk)
        counts.update(e[4]+'_'+e[5] for e in chunk)
        dt=time.monotonic()-started
        status=dict(step=step,tokens=nt,supervised=ns,examples=nx,patches=len(ids),loss=sum(losses[-10:])/len(losses[-10:]),
                    grad=grad.item(),lr=lr,tps=nt/dt,supervised_tps=ns/dt,step_sec=dt/step,
                    peak_gb=torch.cuda.max_memory_allocated()/1e9,seconds=time.monotonic()-t0)
        if step==1 or step%10==0:
            print(json.dumps(status),flush=True)
            dump(out/'progress.json',status)
        if step>=c['steps'] or (c.get('deadline') and time.time()>c['deadline']):break
    status['distribution']=counts
    status['initial_loss']=losses[0]
    if shutil.disk_usage('.').free<((4 if rank else 7)<<30):raise RuntimeError('low free disk')
    ck=out/'model'
    if not rank:model.bfloat16()
    model.save_pretrained(ck,safe_serialization=True)
    dump(out/'train.json',status)
    print(status,flush=True)

if __name__=='__main__':
    import sys
    out=Path(sys.argv[1])
    train(json.loads((out/'config.json').read_text()),out)
