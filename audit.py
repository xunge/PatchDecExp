import sys, random, json, hashlib
from collections import Counter, defaultdict
from pathlib import Path
from legacy import read, encode, decode, pair
v=Path('../PatchDecCodex')
full=Path('../dataset_patchdec_v14_full')
def main():
    idx={}
    for name,root in [('45',v/'v45'),('55',v/'v55'),('14',full)]:
        idx[name]=list(read(root/'index.jsonl'))
    out={}
    for s in ('train','validation','test'):
        raw=[d for d in idx['14'] if d['split']==s]
        orig={d['project'] for d in raw}
        g=list(read(v/'data'/f'{s}.jsonl'))
        pr={x['project'] for x in g}
        out[s]=[len(orig),len(pr),sorted(pr-orig)]
        if s=='train':
            train=pr
            dw=defaultdict(Counter)
            for x in g:
                for opt,ab in x['views'].items():
                    for d in ab:
                        dw[opt].update({'sides':1,'mapped':len(d['loc']),'positive':sum(d['loc'].values()),'no_positive':int(not any(d['loc'].values()))})
            out['dwarf']=dw
        else:out['train_overlap_'+s]=sorted(train&orig)
    for a,b in [('45','55'),('14','55'),('14','45')]:
        out[a+'_'+b]={k:len({x[k] for x in idx[a]}&{x[k] for x in idx[b]}) for k in ('sample_id','patch_id','project','assembly_pair_sha256')}
    gates=list(read(v/'eval/expanded/gate.jsonl'))
    out['gate']= {k:[min(sc),sum(sc)/len(sc),max(sc)] for k in ('before','after','forward','reverse') if (sc:=[r['change_score'] for r in gates if r['id'][1]==k])}
    out['predictions']=Counter('truncated' if not r['complete'] else 'invalid' if not r['valid'] else 'valid' for r in read(v/'eval/expanded/predictions.jsonl'))
    json.dump(out,open('reports/v1.json','w'),indent=2)
    print(out)
if __name__=='__main__':main()
