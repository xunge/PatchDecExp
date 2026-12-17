from formats import *
from collections import Counter,defaultdict
from tokenizers import Tokenizer
from itertools import product
from build import root
from canonical import canonical
from build import fix
from pathlib import Path
tok=Tokenizer.from_file(BASE+'/tokenizer.json')
def inspect():
    counts=Counter()
    by_opt=defaultdict(Counter)
    partitions={}
    for name in ('test','validation','dev','train'):
        for g in read('data/'+name+'.jsonl'):
            for i,j,k in g['choices']:
                if i!=j:continue
                if k!='f':continue
                ex=sample(g,i,j,k)
                p,t=render(ex,'B2')[0]
                a,b=decode(t)
                assert encode(a,b)==t
                assert ex['x']!=ex['y'] and a!=b
                counts['same']+=1
                for x in (ex['x'],ex['y']):
                    defs=set(re.findall(r'^# ((?:str|arr)\d+) ',x,re.M))
                    referenced=set(re.findall(r'\b(?:str|arr)\d+\b',x.split('# [DATA]')[0]))
                    if referenced-defs:counts['missing_data']+=1
                if name!='train':continue
                y=tok.encode(t,add_special_tokens=False)
                c=by_opt[i]
                c['rows']+=1
                c['tokens']+=len(y.ids)
                c['cross_newline']+=sum('\n' in t[a:b] and t[a:b].strip()!='' for a,b in y.offsets)
                c['changed']+=len(changed(t))
    for split in ('train','validation','test'):
        for d in read(root/(split+'.jsonl')):
            counts['v14']+=1
            raw=tuple(d['source_normalized_'+k].rstrip('\n') for k in ['before','after'])
            counts['diff_mismatch']+=decode(d['source_normalized_diff'])!=raw
    # Recheck original V1 predictions and mini dataset independently.
    old=list(read('../PatchDecCodex/eval/expanded/predictions.jsonl'))
    counts['v1_over_budget_gold']=sum(len(tok.encode(r['gold'],add_special_tokens=False).ids)>=384 for r in old)
    counts['v1_early_empty']=sum(not r['text'] and r['complete'] for r in old)
    counts['v1_no_eos']=sum(not r['complete'] for r in old)
    dump('reports/quality.json',{'stats':counts,'opt':by_opt})
    print(counts,by_opt)
if __name__=='__main__':inspect()
