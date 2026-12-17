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

def scripted(diff):
    # Start offsets refer to the unmodified before text, never to an evolving buffer.
    import difflib
    before,after=decode(diff)
    a,b=before.splitlines(),after.splitlines()
    edits=[[i,j-i,b[k:l]] for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal']
    return before+'\n@@EDITS@@\n'+json.dumps(edits,ensure_ascii=False,separators=(',',':'))

def apply_script(text):
    before,sep,tail=text.partition('\n@@EDITS@@\n')
    if not sep or not before.strip():raise ValueError('missing script')
    a=before.splitlines()
    v=json.loads(tail)
    if not isinstance(v,list):raise ValueError('not a list')
    b=[]
    offset=0
    for entry in v:
        if not isinstance(entry,list) or len(entry)!=3:raise ValueError('invalid edit')
        i,n,add=entry
        if type(i)!=int or type(n)!=int or i<offset or n<0 or i+n>len(a):raise ValueError('invalid offset')
        if not isinstance(add,list) or not all(isinstance(s,str) and '\n' not in s and '\r' not in s for s in add):raise ValueError('invalid replacement')
        b.extend(a[offset:i]+add)
        offset=i+n
    after='\n'.join(b+a[offset:])
    if not after.strip():raise ValueError('empty result')
    return encode(before,after)

def visible_data(x,y):
    """Compress DATA aliases using only the two supplied assemblies."""
    names={}
    counters={'str':0,'arr':0}
    def rename(m):
        typ=m[1]
        if not typ:return m[0]
        if m[0] not in names:
            names[m[0]]=typ+str(counters[typ])
            counters[typ]+=1
        return names[m[0]]
    pattern=re.compile(r'"(?:\\.|[^"\\])*"|\b(str|arr)\d+\b')
    return pattern.sub(rename,x),pattern.sub(rename,y)

def sample(g,i,j,k,legacy=False):
    a,b={'f':(0,1),'r':(1,0),'b':(0,0),'a':(1,1)}[k]
    x,y,u,v=localize(g['views'][i][a]['asm'],g['views'][j][b]['asm'],g['src'][a],g['src'][b])
    if not legacy:x,y=visible_data(x,y)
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
    elif task=='B4':
        instruction='Recover C before, then @@EDITS@@ and JSON [line,delete_count,new_lines] edits (zero-based).'
        d=scripted(d)
    elif task!='B2':raise ValueError(task)
    return [(f"{instruction}\nBefore:\n{x}\nAfter:\n{y}\nPatch:\n",d)]
