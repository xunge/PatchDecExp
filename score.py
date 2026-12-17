"""Offline metrics for frozen predictions. No model imports or generation."""
from formats import *
from collections import Counter,defaultdict
from difflib import SequenceMatcher
import sys, logging,functools
from rapidfuzz.distance import Levenshtein
logging.getLogger().setLevel(logging.ERROR)
LEX=re.compile(r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\w+|>>=|<<=|->|==|!=|>=|<=|\+\+|--|&&|\|\||[-+*/^%&|]=|<<|>>|[^\s]""")
ANON=re.compile(r'(arg|var|global|func|const|type)(\d+)$')
def alpha(s):
    m={}
    counts=Counter()
    def ren(tok):
        key=tok[0]
        a=ANON.fullmatch(key)
        if not a or key in ('func0',) or a[1]=='arg':return key
        if key not in m:
            counts[a[1]]+=1
            m[key]=a[1]+str(counts[a[1]])
        return m[key]
    return LEX.sub(ren,s)

def extract(row):
    ans=row['answers']
    valid=all(a['complete'] for a in ans)
    raw=ans[0]['text'].rstrip('\n')
    task=row['task']
    if task=='B4':
        try:return apply_script(raw),valid
        except (ValueError,RecursionError):return '',False
    if task=='B1':
        x,y=[r['text'].rstrip('\n') for r in ans]
        return encode(x,y),valid and bool(x.strip() and y.strip())
    if task=='B3':
        if raw=='NO_CHANGE':return '',valid
        return raw,valid and bool(raw) and all(l.startswith(('+','-')) for l in raw.splitlines())
    try:
        a,b=decode(raw)
        return raw,valid and bool(a.strip() and b.strip())
    except ValueError:return raw,False

def loc(s):
    a=b=0
    for l in s.splitlines():
        if l[0]=='-':yield ('-',a)
        if l[0]=='+':yield ('+',b)
        a+=l[0]!='+'
        b+=l[0]!='-'

def units(lines,kind):
    if kind=='token':return Counter((l[0],x) for l in lines for x in LEX.findall(l[1:]))
    if kind=='added':return Counter(l for l in lines if l[0]=='+')
    if kind=='deleted':return Counter(l for l in lines if l[0]=='-')
    return Counter(lines)
def f1(h,p,r):return 2*h/(p+r) if p+r else 0.
def overlap(a,b):return sum((a&b).values())
def sim(a,b):return Levenshtein.normalized_similarity(a,b)
@functools.lru_cache(maxsize=8192)
def code_metrics(a,b):
    if not b.strip():return 0.,0.
    from codebleu import calc_codebleu
    c=calc_codebleu([a],[b],'c')
    return c['codebleu'],c['syntax_match_score']

def row_stats(s,row,relax=False,rich=False):
    pred,ok=extract(row)
    gold=s['gold']
    full=row['task']!='B3'
    if relax:
        if full:gold,pred=alpha(gold),alpha(pred)
        else:gold,pred=alpha('\n'.join(changed(gold))),alpha(pred)
    g=changed(gold)
    p=changed(pred) if ok else []
    r=Counter(n=1,valid=int(ok),truncated=int(any(not a['complete'] for a in row['answers'])),real=int(bool(g)),
              null=int(not g),exact=int(ok and p==g),positive_em=int(ok and p==g and bool(g)),
              false_positive=int(bool(p) and not g),false_negative=int(bool(g) and not p),
              correct_null=int(not g and not p and ok),false_lines=len(p) if not g else 0,
              invalid_null=int(not ok and not g))
    for k in ['token','line','added','deleted']:
        a,b=units(p,k),units(g,k)
        hit=overlap(a,b)
        r[k+'_hit']=hit
        r[k+'_pred']=sum(a.values())
        r[k+'_ref']=sum(b.values())
        if g:r[k+'_macro']=f1(hit,sum(a.values()),sum(b.values()))
    salvage=changed(pred)
    for k in ('token','line'):
        a,b=units(salvage,k),units(g,k)
        r['partial_'+k+'_hit']=overlap(a,b)
        r['partial_'+k+'_pred']=sum(a.values())
    plain=overlap(Counter(x[1:] for x in p),Counter(x[1:] for x in g))
    r['unsigned_match']=plain
    if full:
        r['full']=1
        u,v=decode(gold)
        x,y=decode(pred) if ok else ('','')
        r['both']=int(ok and x==u and y==v)
        r['before']=sim(u,x)
        r['after']=sim(v,y)
        r['source_tok']=(sim(LEX.findall(u),LEX.findall(x))+sim(LEX.findall(v),LEX.findall(y)))/2
        r['ctx']=sim([z for z in gold.splitlines() if z.startswith(' ')],
                      [z for z in pred.splitlines() if z.startswith(' ')]) if ok else 0.
        r['pos_match']=int(ok and bool(g) and list(loc(gold))==list(loc(pred)))
        if rich:
            try:
                a,b=code_metrics(u,x),code_metrics(v,y)
                r['codebleu']=(a[0]+b[0])/2
                r['ast']=(a[1]+b[1])/2
                r['scored']=1
            except Exception as e:
                r['codebleu_fail']=1
                print('CodeBLEU error',str(e)[:140],file=sys.stderr)
    return r
def ratio(a,b):return a/b if b else None
def aggregate(r):
    d={k:r[k] for k in ['n','valid','truncated','real','null','invalid_null','positive_em','false_positive','correct_null','false_negative','both','codebleu_fail']}
    for k in ['token','line','added','deleted']:
        h,p,g=[r[k+'_'+x] for x in ['hit','pred','ref']]
        d[k+'_p']=ratio(h,p)
        d[k+'_r']=ratio(h,g)
        d[k+'_f1']=ratio(2*h,p+g)
        d[k+'_macro']=ratio(r[k+'_macro'],r['real'])
    for k in ('token','line'):
        d['partial_'+k+'_f1']=ratio(2*r['partial_'+k+'_hit'],r['partial_'+k+'_pred']+r[k+'_ref'])
    d.update(format=ratio(r['valid'],r['n']),patch_em=ratio(r['positive_em'],r['real']),
             all_em=ratio(r['exact'],r['n']),extra=r['line_pred']-r['line_hit'],missed=r['line_ref']-r['line_hit'],
             spurious=ratio(r['line_pred']-r['line_hit'],r['line_pred']),
             direction=ratio(r['line_hit'],r['unsigned_match']),position=ratio(r['pos_match'],r['real']) if r['full'] else None,
             no_change_acc=ratio(r['correct_null'],r['null']),fpr=ratio(r['false_positive'],r['null']),
             fnr=ratio(r['false_negative'],r['real']),false_lines=ratio(r['false_lines'],r['null']),
             before=ratio(r['before'],r['full']),after=ratio(r['after'],r['full']),
             edit_sim=ratio(r['before']+r['after'],2*r['full']),token_sim=ratio(r['source_tok'],r['full']),
             context=ratio(r['ctx'],r['full']),both_em=ratio(r['both'],r['full']),
             codebleu=ratio(r['codebleu'],r['scored']),ast=ratio(r['ast'],r['scored']))
    if not r['full']:d['both']=None
    return d
def bins(s):
    yield 'all'
    yield 'project/'+s['project']
    if s['kind']!='f':
        yield 'reverse' if s['kind']=='r' else 'null'
        return
    o=s['opt']
    yield 'positive'
    yield o
    yield 'same' if o[:2]==o[2:] else 'cross'
    yield 'has_O0' if 'O0' in o else 'high'
    a,b=[Counter(s[k].splitlines()) for k in ('x','y')]
    distance=1-f1(overlap(a,b),sum(a.values()),sum(b.values()))
    yield 'distance/'+str(min(3,int(distance*4)))
    n=len(changed(s['gold']))
    yield 'edits/'+('1-2' if n<=2 else '3-4' if n<=4 else '5+')
    m=max(len(x.splitlines()) for x in decode(s['gold']))
    yield 'size/'+('1-15' if m<=15 else '16-30' if m<=30 else '31+')
    if (distance>=.75 and n<=2) or (distance<.1 and n>0):yield 'hard'
def evaluate(folder,part,rich=False):
    cases=list(read('data/'+part+'.jsonl'))
    rows=list(read(folder/(part+'.pred.jsonl')))
    assert len(cases)==len(rows)>0
    summary={}
    examples=defaultdict(list)
    for relax in [False,True]:
        acc=defaultdict(Counter)
        for s,r in zip(cases,rows):
            assert all(s[k]==r[k] for k in ('id','kind','opt','project'))
            v=row_stats(s,r,relax,rich and not relax)
            for key in bins(s):acc[key].update(v)
            if not relax:
                kind='invalid' if not v['valid'] else 'exact' if v['positive_em'] else 'false_positive' if v['false_positive'] else 'true_null' if v['correct_null'] else 'miss' if v['false_negative'] else 'partial'
                if len(examples[kind])<4:examples[kind].append(dict(id=s['id'],opt=s['opt'],gold=s['gold'],pred=extract(r)[0]))
        summary['alpha' if relax else 'strict']={k:aggregate(r) for k,r in acc.items()}
    dump(folder/(part+'.examples.json'),examples)
    dump(folder/(part+'.metrics.json'),summary)
    print(folder,part,summary['strict']['all'],flush=True)
if __name__=='__main__':
    for p in sys.argv[2:]:
        if p!='--rich':evaluate(Path(sys.argv[1]),p,'--rich' in sys.argv)
