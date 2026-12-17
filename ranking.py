"""Model selection can read only development splits."""
from formats import *
def get(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default

def utility(summary):
    m=summary['strict']
    a=m['all']
    p=m['positive']
    # Fixed on the development set. Count invalid/null predictions as failures.
    return sum(w*(x or 0) for w,x in [
        (.30,a['token_f1']),(.28,a['line_f1']),(.12,p['patch_em']),
        (.12,a['no_change_acc']),(.10,1-p['fnr']),(.08,a['format'])])

def ranked(split='screen',names=None,full=False):
    assert split in ('screen','dev_cases')
    rows=[]
    for d in Path('runs').iterdir():
        if d.name=='null30':continue  # pre-filter control pool fell short, rerun as quota30
        if names is not None and d.name not in names:continue
        c=get(d/'config.json')
        if not c or c.get('revision',1)<2 or c['mini'] or full and c['task']=='B3':continue
        s=get(d/(split+'.metrics.json'))
        if s:
            rows.append(dict(name=d.name,metric=utility(s),task=c['task'],split=split,checkpoint=str(d/'model')))
    return sorted(rows,key=lambda r:(-r['metric'],r['name']))
