import time,shutil
from ranking import *
from collections import Counter
print(time.ctime(), round(shutil.disk_usage('.').free/2**30,1),'GiB free')
events=list(read('experiments.jsonl'))
latest={e['name']:e['status'] for e in events}
print(Counter(latest.values()),'last',[(r['name'],r['status']) for r in events[-6:]])
for name,state in latest.items():
    if state in ('running','trained','failed','oom-retry'):
        d=Path('runs')/name
        p=get(d/'progress.json',{})
        print(name,state,p.get('step'),p.get('loss'),(d/'gen.log').read_text().splitlines()[-1][:110] if (d/'gen.log').exists() else '')
for key in ('screen','dev_cases'):
    print(key,[(x['name'],round(x['metric'],4)) for x in ranked(key)[:5]])
print('done',get('reports/done.json'))
