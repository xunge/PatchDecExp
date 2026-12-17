"""Inference only. Prompt construction never reads reference code."""
import time,sys,os
from formats import *
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel

def prompts(s,task):
    return [p for p,_ in render(dict(x=s['x'],y=s['y'],gold=' '),task)]

@torch.inference_mode()
def generate(folder,parts):
    c=json.loads((folder/'config.json').read_text())
    tok=AutoTokenizer.from_pretrained(c['base'],local_files_only=True,padding_side='left')
    tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(c['base'] if c['rank'] else folder/'model',
                         local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    if c['rank']:
        model=PeftModel.from_pretrained(model,folder/'model').merge_and_unload()
    model.eval()
    for part in parts:
        dest=folder/(part+'.pred.jsonl')
        if dest.exists():continue
        rows=list(read('data/'+part+'.jsonl'))
        cases=[prompts(s,c['task']) for s in rows]
        queries={p:[tok.bos_token_id]+tok.encode(p,add_special_tokens=False) for group in cases for p in group}
        tmp=folder/(part+'.partial')
        answers={r['key']:r for r in read(tmp)} if tmp.exists() else {}
        pending=sorted((p for p in queries if digest(p) not in answers),key=lambda x:len(queries[x]))
        start=time.monotonic()
        limit=int(os.getenv('GEN_BATCH','40'))
        maximum=1024 if part not in ('mini','screen') else 640
        with tmp.open('a') as stream:
            while pending:
                n=min(limit,len(pending))
                while n>1 and n*len(queries[pending[n-1]])>70000:n-=1
                group=pending[:n]
                length=len(queries[group[-1]])
                if length>=16384:
                    group=[pending[0]]
                    out=[[]]
                else:
                    ids=torch.tensor([[tok.eos_token_id]*(length-len(queries[p]))+queries[p] for p in group],device='cuda')
                    mask=(torch.arange(length,device='cuda')[None,:]>=torch.tensor([length-len(queries[p]) for p in group],device='cuda')[:,None]).long()
                    try:
                        budget=min(maximum,16384-length)
                        if os.getenv('FAST','0')=='1':
                            from fast import greedy
                            out=greedy(model,ids,mask,budget,tok.eos_token_id)
                        else:
                            generated=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=budget,
                                do_sample=False,pad_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id)
                            out=generated[:,length:].tolist()
                            del generated
                    except torch.cuda.OutOfMemoryError:
                        if n==1:raise
                        limit=max(1,n//2)
                        torch.cuda.empty_cache()
                        continue
                for p,seq in zip(group,out):
                    complete=tok.eos_token_id in seq
                    if complete:seq=seq[:seq.index(tok.eos_token_id)]
                    key=digest(p)
                    r=dict(key=key,text=tok.decode(seq,clean_up_tokenization_spaces=False),complete=complete,
                           input_tokens=len(queries[p]),generated=len(seq),too_long=len(queries[p])>=16384)
                    answers[key]=r
                    print(json.dumps(r),file=stream)
                stream.flush()
                pending=pending[len(group):]
                print(part,len(answers),'/',len(queries),round(time.monotonic()-start,2),flush=True)
        result=[]
        for s,group in zip(rows,cases):
            result.append({k:s[k] for k in ('id','opt','kind','project')}|dict(task=c['task'],answers=[answers[digest(p)] for p in group]))
        write(str(dest)+'.tmp',result)
        Path(str(dest)+'.tmp').replace(dest)
        dump(folder/(part+'.timing.json'),dict(seconds=time.monotonic()-start,prompts=len(queries),cases=len(cases),limit=maximum,fast=os.getenv('FAST','0')))

if __name__=='__main__':generate(Path(sys.argv[1]),sys.argv[2:])
