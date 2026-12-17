import json,re,hashlib
from pathlib import Path
from legacy import encode,decode,localize,read,BASE,prompt

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def dump(path, obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
    tmp.replace(path)

def write(path,rows):
    with open(path,'w') as f:
        for r in rows:print(json.dumps(r,ensure_ascii=False),file=f)

def changed(d):
    return [line for line in d.splitlines() if line.startswith(('+','-'))]

def sample(g,i,j,k):
    a,b={'f':(0,1),'r':(1,0),'b':(0,0),'a':(1,1)}[k]
    x,y,u,v=localize(g['views'][i][a]['asm'],g['views'][j][b]['asm'],g['src'][a],g['src'][b])
    return dict(id=g['id'],project=g['project'],opt=i+j,kind=k,x=x,y=y,gold=encode(u,v))

def render(s,task):
    x,y=s['x'],s['y']
    d=s['gold']
    if task=='B1':
        return [(f"Assembly:\n{x}\nC:\n",a) for x,a in zip((x,y),decode(d))]
    if task=='B5':return [(prompt(x,y),d)]
    instruction="Recover full C diff. Prefix shared lines with space, removals with -, additions with +."
    if task=='B3':
        instruction="Recover only deleted (-) and added (+) C lines. If unchanged, write NO_CHANGE."
        d='\n'.join(changed(d)) or 'NO_CHANGE'
    elif task!='B2':raise ValueError(task)
    return [(f"{instruction}\nBefore:\n{x}\nAfter:\n{y}\nPatch:\n",d)]
