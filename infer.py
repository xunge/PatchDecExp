"""Local inference from two normalized V14 assembly text files."""
import argparse
from formats import *
from generate import prompts
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--max-new',type=int,default=1024)
    args=p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):raise ValueError('output directory must be new or empty')
    c=json.loads((args.run/'config.json').read_text())
    x,y=visible_data(*localize(*['\n'.join(k.strip() for k in path.read_text().splitlines()) for path in (args.before,args.after)]))
    tok=AutoTokenizer.from_pretrained(c['base'],local_files_only=True)
    ck=args.run/'model'
    model=AutoModelForCausalLM.from_pretrained(c['base'] if c['rank'] else ck,local_files_only=True,
          torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':0})
    if c['rank']:model=PeftModel.from_pretrained(model,ck).merge_and_unload()
    model.eval()
    texts=[]
    complete=True
    for text in prompts(dict(x=x,y=y),c['task']):
        ids=torch.tensor([[tok.bos_token_id]+tok.encode(text,add_special_tokens=False)],device='cuda')
        room=model.config.max_position_embeddings-ids.shape[1]
        if room<1:raise ValueError('input exceeds context; no truncation')
        seq=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=min(room,args.max_new),
                           eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id,use_cache=True)[0,ids.shape[1]:].tolist()
        complete=complete and tok.eos_token_id in seq
        if tok.eos_token_id in seq:seq=seq[:seq.index(tok.eos_token_id)]
        texts.append(tok.decode(seq,clean_up_tokenization_spaces=False).rstrip('\n'))
    args.out.mkdir(exist_ok=True,parents=True)
    dump(args.out/'raw.json',dict(model=str(args.run),task=c['task'],text=texts,complete=complete))
    if not complete:raise ValueError('incomplete generation; raw text saved')
    if c['task']=='B3':
        if texts[0]!='NO_CHANGE' and (not texts[0] or len(changed(texts[0]))!=len(texts[0].splitlines())):
            raise ValueError('invalid compact output')
        patch=texts[0]
    else:
        if c['task']=='B1':patch=encode(*texts)
        elif c['task']=='B4':patch=apply_script(texts[0])
        else:patch=texts[0]
        a,b=decode(patch)
        if not a.strip() or not b.strip():raise ValueError('empty side')
        for filename,s in [('before.c',a),('after.c',b)]:
            (args.out/filename).write_text(s+'\n')
    (args.out/'patch.diff').write_text(patch+'\n')
    print(patch)
if __name__=='__main__':main()
