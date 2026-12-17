"""Build cached groups, held-out sets and exact token coverage."""
import itertools,random,re,json
from collections import Counter,defaultdict
from pathlib import Path
from canonical import canonical
from formats import *
from tokenizers import Tokenizer

root=Path(__file__).resolve().parent.parent/'dataset_patchdec_v14_full'
dev={'pcre2','hiredis','xz','jansson','libpcap'}
stats=Counter()
cache=Path('data')
tok=Tokenizer.from_file(BASE+'/tokenizer.json')
def normal(s):
    return re.sub(r'\s+', '',s)
def fix(g):
    # DATA slot numbers can be local to their assembly pair. Unify exact payloads only.
    pool={}
    for ab in g['views'].values():
        for view in ab:
            s=view['asm']
            mapping={}
            for key,payload in re.findall(r'^# ((?:str|arr)\d+) (.+)$',s,re.M):
                typ=key.rstrip('0123456789')
                mapping[key]=pool.setdefault((typ,payload),typ+str(len(pool)))
            def replace(m):
                return mapping.get(m[0],m[0])
            view['asm']=re.sub(r'"(?:\\.|[^"\\])*"|\b(?:str|arr)\d+\b',replace,s)
    return g

def groups():
    for split in ('test','validation','train'):
        byid=defaultdict(list)
        for row in read(root/(split+'.jsonl')):
            byid[row['patch_id']].append(row)
        for pid,rows in byid.items():
            if len({r['optimization'] for r in rows})!=len(rows):
                stats['duplicate_opt']+=1
                continue
            try:
                g=fix(canonical(rows))
            except ValueError as e:
                stats[str(e)]+=1
                continue
            g['split']='dev' if split=='train' and g['project'] in dev else split
            yield g
def approx(s):
    # Fingerprint away layout and anonymous identifier numbers for clone exclusion.
    return digest(re.sub(r'\b(arg|func|var|global|type|const)\d+\b',r'\1',' '.join(s.split())))
def taskkind(s):
    a='\n'.join(changed(s['gold']))
    if len(changed(s['gold']))==1:return 'statement'
    if re.search(r'\bfunc\d+\(',a):return 'call'
    if re.search(r'(>=|<=|==|!=|<|>)',a.replace('->','')):return 'condition'
    if re.search(r'\b\d+\b',a):return 'constant'
    return 'other'
def mini(gs):
    choices=defaultdict(list)
    for g in gs:
        if g['split']!='train' or 'O0' not in g['views'] or 'O3' not in g['views']:continue
        s=sample(g,'O0','O3','f')
        if len(s['x'])+len(s['y'])>1300 or len(s['gold'])>480 or s['x']==s['y']:continue
        if any(g['views']['O0'][k]['asm']==g['views']['O3'][k]['asm'] for k in [0,1]):continue
        choices[taskkind(s)].append(g)
    print('mini pool',{k:len(v) for k,v in choices.items()},flush=True)
    selected=[]
    for k in ['constant','condition','call','statement']:
        selected+=choices[k][:4]
    for g in sum(choices.values(),[]):
        if len(selected)>=16:break
        if g not in selected:selected.append(g)
    assert len(selected)==16
    rows=[]
    for n,g in enumerate(selected):
        for i,j,k in [('O0','O0' if n%2 else 'O3','f'),('O0','O3','b' if n%2 else 'a')]:
            rows.append(sample(g,i,j,k))
    assert len(set((r['x'],r['y']) for r in rows))==32
    write('data/mini.jsonl',rows)

def lengths(rows):
    texts=[t for s in rows for t in render(s,'B2')[0]]
    enc=tok.encode_batch_fast(texts,add_special_tokens=False)
    return [len(a.ids)+len(b.ids)+2 for a,b in zip(enc[::2],enc[1::2])]

def run():
    gs=list(groups())
    rng=random.Random(73)
    rng.shuffle(gs)
    gs.sort(key=lambda g:['test','validation','dev','train'].index(g['split']))
    frozen={}
    keep=[]
    for g in gs:
        keys={approx(s) for s in g['src']}|{digest(v['asm']) for ab in g['views'].values() for v in ab}
        if any(frozen.get(k,g['split'])!=g['split'] for k in keys):
            stats['clone_'+g['split']]+=1
            continue
        for k in keys:frozen[k]=g['split']
        keep.append(g)
    print('kept',len(keep),stats,flush=True)
    seen={}
    blocked=set()
    for n,g in enumerate(keep):
        if n%1000==0:print('audit',n,flush=True)
        candidates=[]
        for i,j in itertools.product(g['views'],repeat=2):
            for k in ['f','r']+(['a','b'] if i!=j else []):
                r=sample(g,i,j,k)
                if r['x']==r['y']:
                    stats['equal_'+k]+=1
                    continue
                a=digest(r['x']+'\0'+r['y'])
                b=digest(r['gold'])
                old=seen.setdefault(a,b)
                if old!=b:blocked.add(a)
                candidates.append((i,j,k,a))
        g['choices']=candidates
    stats['conflicts']=len(blocked)
    for g in keep:
        g['choices']=[(i,j,k) for i,j,k,a in g['choices'] if a not in blocked]
    keep=[g for g in keep if any(k=='f' for i,j,k in g['choices'])]
    mini([g for g in keep if all(t in g['choices'] for t in [('O0','O0','f'),('O0','O3','f'),('O0','O3','a'),('O0','O3','b')])])
    dump('data/conflicts.json',sorted(blocked))
    for split in ('dev','validation','test','train'):
        group=[g for g in keep if g['split']==split]
        write('data/'+split+'.jsonl',group)
        stats[split]=len(group)
        stats[split+'_multi']=sum(len(g['views'])>1 for g in group)
        if split=='train':
            for start in range(0,len(group),64):
                items=[sample(g,i,j,k) for g in group[start:start+64] for i,j,k in g['choices'] if i==j and k=='f']
                for length in lengths(items):
                    stats['rows']+=1
                    for cap in (2048,4096,8192,16384):stats[str(cap)]+=int(length<=cap)
        else:
            rows=[]
            for g in group:
                pos=[t for t in g['choices'] if t[2]=='f']
                same=[t for t in pos if t[0]==t[1]]
                cross=[t for t in pos if t[0]!=t[1]]
                if same:rows.append(sample(g,*rng.choice(same)))
                if cross:
                    i,j,k=rng.choice(cross)
                    rows.append(sample(g,i,j,k))
                    null=[t for t in g['choices'] if t[:2]==(i,j) and t[-1] in ('a','b')]
                    if null:rows.append(sample(g,*rng.choice(null)))
            rng.shuffle(rows)
            write(f'data/{split}_cases.jsonl',rows)
            if split=='dev':
                # Same fixed screen for every candidate. Final dev evaluation uses all cases.
                screen=[]
                for kind in ('same','cross','null'):
                    sub=[s for s in rows if ('null' if s['kind']!='f' else 'same' if s['opt'][:2]==s['opt'][2:] else 'cross')==kind]
                    screen.extend(sub[:24])
                write('data/screen.jsonl',screen)
        print(split,len(group),flush=True)
    write('data/legacy24.jsonl',[sample(g,i,j,k,legacy=True) for g in read(root.parent/'PatchDecCodex/data/test.jsonl') for i,j,k in ([(a,b,'f') for a,b in itertools.product(sorted(g['views']),repeat=2)]+[('O3','O0','r'),('O0','O3','a'),('O0','O3','b')])])
    dump('data/stats.json',stats)
    print(stats)
if __name__=='__main__':run()
