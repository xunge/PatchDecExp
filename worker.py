"""Run a resumable experiment. Keep every successful checkpoint and prediction."""
from formats import *
import sys,time,os,subprocess,shutil
def call(cmd,out,log):
    with (out/log).open('a') as f:
        print(time.strftime('%FT%TZ',time.gmtime()),' '.join(cmd),file=f,flush=True)
        return subprocess.call([sys.executable,'-u',*cmd],stdout=f,stderr=subprocess.STDOUT)==0
def event(name,status,**extra):
    d=dict(name=name,time=time.time(),status=status,device=os.environ.get('CUDA_VISIBLE_DEVICES'))|extra
    with open('experiments.jsonl','a') as f:print(json.dumps(d),file=f)
    print(d,flush=True)
def run(out,parts):
    c=json.loads((out/'config.json').read_text())
    name=c['name']
    event(name,'running',parts=parts,config=c)
    if not (out/'train.json').exists():
        if shutil.disk_usage('.').free<(10<<30):raise RuntimeError('free space below 10 GiB')
        for i in range(3):
            if call(['sft.py',str(out)],out,'train.log'):break
            if 'out of memory' not in (out/'train.log').read_text().lower()[-6000:] or i==2:raise RuntimeError('training failed')
            c.update(micro=max(c['micro']//2,1024),gc=True)
            event(name,'oom-retry',config=c)
            dump(out/'config.json',c)
        event(name,'trained',train=json.loads((out/'train.json').read_text()))
    missing=[s for s in parts if not (out/(s+'.pred.jsonl')).exists()]
    if missing and not call(['generate.py',str(out),*missing],out,'gen.log'):raise RuntimeError('generation failed')
    for part in parts:
        if (out/(part+'.metrics.json')).exists():continue
        if not call(['score.py',str(out),part],out,'score.log'):raise RuntimeError('metrics failed')
    event(name,'complete',parts=parts)
if __name__=='__main__':
    try:run(Path('runs')/sys.argv[1],sys.argv[2:] or ['screen'])
    except Exception as e:
        event(sys.argv[1],'failed',error=str(e))
        raise
