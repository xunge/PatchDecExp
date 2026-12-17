"""Never select a checkpoint using any original validation/test case."""
from formats import *
from collections import Counter
from canonical import canonical
from build import fix,root
from tokenizers import Tokenizer
from itertools import product
import random
tokenizer=Tokenizer.from_file(BASE+'/tokenizer.json')
stat={}
for split in ('validation','test'):
    records=[]
    for d in read(root/(split+'.jsonl')):
        g=fix(canonical([d]))
        s=sample(g,d['optimization'],d['optimization'],'f')
        s['sample_id']=d['sample_id']
        records.append(s)
    write(f'data/original_{split}.jsonl',records)
    stat[split]=dict(total=len(records),patches=len(set(r['id'] for r in records)))
legacy=Path('runs/V1')
legacy.mkdir(exist_ok=True)
preds={(d['id'],d['opt'],d['kind']):d for d in read('../PatchDecCodex/eval/expanded/predictions.jsonl')}
converted=[]
for s in read('data/legacy24.jsonl'):
    r=preds[s['id'],s['opt'],dict(f='forward',r='reverse',a='after',b='before')[s['kind']]]
    assert r['gold']==s['gold']
    converted.append({k:s[k] for k in ('id','project','kind','opt')}|dict(task='B5',answers=[dict(text=r['text'],complete=r['complete'])]))
write(legacy/'legacy24.pred.jsonl',converted)
# Fixed secondary development sample with high optimization, low optimization, and hard controls.
rows=list(read('data/dev_cases.jsonl'))
from score import bins
hard=[r for r in rows if 'hard' in list(bins(r))]
stat['hard_dev']=len(hard)
write('data/hard_dev.jsonl',hard)
test=list(read('data/test_cases.jsonl'))
write('data/hard_test.jsonl',[s for s in test if 'hard' in list(bins(s))])
# Keep matrix separate from the version-1 paired comparison.
matrix=[]
for g in read('data/test.jsonl'):
    if len(g['views'])==4:
        for i,j,k in g['choices']:
            if k=='f':matrix.append(sample(g,i,j,k))
write('data/matrix.jsonl',matrix)
stat['matrix']=dict(total=len(matrix),patches=len(set(r['id'] for r in matrix)))
stat['full_by_opt']=Counter(r['opt'] for r in matrix)
for part in ['screen','dev_cases','test_cases','mini','legacy24','hard_test']:
    cases=list(read('data/'+part+'.jsonl'))
    stat[part]=dict(patches=len(set(x['id'] for x in cases)),total=len(cases),kind=Counter(x['kind'] for x in cases),
        targets_over_384=sum(len(tokenizer.encode(s['gold'],add_special_tokens=False).ids)>=384 for s in cases))
dump('reports/sets.json',stat)
print(stat)
