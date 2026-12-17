"""Greedy decoder with preallocated KV and a CUDA graph for the one-token phase."""
import torch
from transformers import StaticCache

@torch.inference_mode()
def greedy(model,ids,mask,maximum,eos):
    n,length=ids.shape
    device=ids.device
    end=length+maximum
    cache=StaticCache(config=model.config,max_batch_size=n,max_cache_len=end,device=device,dtype=model.dtype)
    pos=mask.cumsum(-1)-1
    pos.masked_fill_(mask==0,1)
    first=model(input_ids=ids,position_ids=pos,attention_mask=mask,past_key_values=cache,
                cache_position=torch.arange(length,device=device),use_cache=True,logits_to_keep=1)
    cur=first.logits[:,-1].argmax(-1,keepdim=True).contiguous()
    sent=cur.eq(eos)
    result=torch.empty((n,maximum),dtype=torch.long,device=device)
    result[:,0]=cur[:,0]
    offset=torch.tensor([length],device=device)
    positions=pos[:,-1:].clone()+1
    steps=torch.arange(end,device=device)
    left=length-mask.sum(-1,keepdim=True)
    def one():
        valid=((steps>=left)&(steps<=offset))[:,None,None,:]
        causal=torch.zeros(valid.shape,device=device,dtype=model.dtype).masked_fill_(~valid,torch.finfo(model.dtype).min)
        return model(input_ids=cur,position_ids=positions,attention_mask=causal,
               past_key_values=cache,cache_position=offset,use_cache=True,logits_to_keep=1).logits[:,-1].argmax(-1,keepdim=True)
    if maximum>1:
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):one()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): nxt=one()
        for j in range(1,maximum):
            graph.replay()
            cur.copy_(nxt)
            result[:,j]=cur[:,0]
            sent.logical_or_(cur.eq(eos))
            offset.add_(1)
            positions.add_(1)
            if j%16==0 and sent.all().item():return result[:,:j+1].tolist()
    return result.tolist()

if __name__=='__main__':
    import time
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from formats import BASE,render,read
    tok=AutoTokenizer.from_pretrained(BASE,padding_side='left')
    tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained('runs/B2full/model',device_map={'':0},torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    cases=sorted(read('data/screen.jsonl'),key=lambda s:len(s['x'])+len(s['y']))[:8]
    x=tok([render(s,'B2')[0][0] for s in cases],padding=True,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        t=time.monotonic()
        ref=model.generate(**x,max_new_tokens=128,do_sample=False,pad_token_id=tok.eos_token_id)[:,x.input_ids.size(1):].tolist()
        print('HF',time.monotonic()-t)
        t=time.monotonic()
        got=greedy(model,x.input_ids,x.attention_mask,128,tok.eos_token_id)
        print('static',time.monotonic()-t)
        def clip(a):return a[:a.index(tok.eos_token_id)] if tok.eos_token_id in a else a
        print('exact',sum(clip(a)==clip(b) for a,b in zip(ref,got)),len(cases))
        assert all(clip(a)==clip(b) for a,b in zip(ref,got))
