"""Cluster by independent patch ID. All-case primary analysis plus paired-valid diagnostic."""
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
from score import *
names=['V1matched','matched_domainCompact','focus_domainFull']

def analysis(part):
    src=list(read('data/'+part+'.jsonl'))
    predictions={n:list(read(Path('runs')/n/(part+'.pred.jsonl'))) for n in names}
    assert all(len(src)==len(v) for v in predictions.values())
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for i,s in enumerate(src):
        stat={}
        for n in names:
            row=predictions[n][i]
            assert all(row[k]==s[k] for k in ('id','kind','opt','project'))
            v=stat[n]=row_stats(s,row)
            v['too_long']=int(any(x.get('too_long') for x in row['answers']))
        for k in ['all',*set(bins(s)).intersection({'null','positive','high','same','cross','hard'})]:
            for n in names:groups[k][n][s['id']].update(stat[n])
        if s['kind']=='f' and all(x['valid'] for x in stat.values()):
            for n in names:groups['valid_all'][n][s['id']].update(stat[n])
    summary={}
    for k,ref in groups.items():
        ids=sorted(ref[names[0]])
        size=len(ids)
        support={n:sum(ref[n].values(),Counter()) for n in names}
        arrays={}
        keys='token_hit token_pred token_ref line_hit line_pred line_ref positive_em real false_positive null correct_null'.split()
        for name in names:
            arrays[name]=np.array([[ref[name][pid][f] for f in keys] for pid in ids],dtype='float64')
        # 10000 paired bootstrap replicates expressed as multinomial multiplicities.
        weights=np.random.default_rng(1701).multinomial(size,[1./size]*size,size=10000)
        scores={}
        for n in names:
            x=weights@arrays[n]
            div=lambda a,b:np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
            scores[n]={'token_f1':div(2*x[:,0],x[:,1]+x[:,2]),'line_f1':div(2*x[:,3],x[:,4]+x[:,5]),
                       'patch_em':div(x[:,6],x[:,7]),'fpr':div(x[:,8],x[:,9]),'no_change_acc':div(x[:,10],x[:,9])}
        row={'clusters':size}
        for n in names:
            a=aggregate(support[n])
            a['too_long']=support[n]['too_long']
            row[n]=a
            if n!=names[0]:
                for f,v in scores[n].items():
                    d=v-scores[names[0]][f]
                    if not np.isnan(d).all():
                        a[f+'_delta_ci95']=np.nanquantile(d,[.025,.975]).tolist()
        summary[k]=row
    return summary

if __name__=='__main__':
    for part in sys.argv[1:] or ['original_test','legacy24','test_cases','matrix']:
        r=analysis(part)
        dump('reports/paired_'+part+'.json',r)
        for k,row in r.items():
            if k in ('positive','valid_all','high','cross','null'):
                print(part,k,row['clusters'],[(n,row[n]['n'],row[n]['valid'],round(row[n]['token_f1'] or 0,4),round(row[n]['line_f1'] or 0,4),row[n]['positive_em'],row[n]['too_long']) for n in names],flush=True)
