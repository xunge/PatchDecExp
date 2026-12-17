"""Paired cluster bootstrap for the locked legacy-24 set. Never used by selection."""
import argparse
import numpy as np
from score import row_stats
from formats import *

def collect(path):
    out={}
    for s,r in zip(read('data/legacy24.jsonl'),read(path/'legacy24.pred.jsonl'),strict=True):
        assert (s['id'],s['kind'],s['opt'])==(r['id'],r['kind'],r['opt'])
        if s['kind']=='r':continue
        group=out.setdefault(s['id'],{})
        res=row_stats(s,r)
        if s['kind']=='f':
            labels=['positive', 'cross' if s['opt'][:2]!=s['opt'][2:] else 'same',
                    'has_O0' if 'O0' in s['opt'] else 'high']
        else:labels=['null']
        for lab in labels:
            for key in ('token_hit','token_ref','token_pred','line_hit','line_ref','line_pred','positive_em','real','null','correct_null','false_positive','false_negative'):
                name=lab+'_'+key
                group[name]=group.get(name,0)+res[key]
    assert len(out)==24
    return out

def calculate(data,ids,idx):
    result={}
    for label in ('positive','same','cross','has_O0','high','null'):
        def total(k):
            values=np.array([data[i][label+'_'+k] for i in ids])
            return values[idx].sum(axis=1)
        if label=='null':
            result['null_fpr']=total('false_positive')/total('null')
            result['null_acc']=total('correct_null')/total('null')
            continue
        for k in ('token','line'):
            result[label+'_'+k+'_f1']=2*total(k+'_hit')/(total(k+'_ref')+total(k+'_pred'))
        result[label+'_em']=total('positive_em')/total('real')
        result[label+'_fnr']=total('false_negative')/total('real')
    return result

def compare(name,baseline_name='V1'):
    a=collect(Path('runs')/baseline_name)
    b=collect(Path('runs')/name)
    ids=sorted(a)
    assert ids==sorted(b)
    idx=np.vstack([np.arange(24),np.random.default_rng(1701).integers(0,24,(10000,24))])
    baseline=calculate(a,ids,idx)
    new=calculate(b,ids,idx)
    result={}
    for k,old in baseline.items():
        delta=new[k]-old
        result[k]=dict(v1=float(old[0]),v2=float(new[k][0]),delta=float(delta[0]),
                       interval=np.quantile(delta[1:],[.025,.975]).tolist())
    dest='legacy24.paired.json' if baseline_name=='V1' else 'legacy24.matched.json'
    dump(Path('runs')/name/dest,result)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--baseline',default='V1')
    args=p.parse_args()
    print(compare(args.name,args.baseline))
