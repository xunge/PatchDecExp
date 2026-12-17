"""Local two-lane scheduler. Development-only selection and frozen test dispatch."""
import os,time,shutil,fcntl,sys,subprocess,traceback,threading,queue
from concurrent.futures import ThreadPoolExecutor
from config import config,store
from ranking import *
from worker import event
NAMES=['clean_B2full','clean_B3full','clean_B1full','clean_B5full','clean_B2r16','clean_B2r64']
START=int(Path('started').read_text())
END=START+int(os.getenv('BUDGET_SECONDS','28800'))
lock=threading.Lock()

def decision(key,fn):
    path=Path('reports')/(key+'.json')
    if not path.exists():dump(path,fn())
    return get(path)

def available():
    return END-time.time()

def status():
    subprocess.run([sys.executable,'report.py'],check=False)

def launch(gpu,name,split):
    out=Path('runs')/name
    if (out/(split+'.metrics.json')).exists():return
    if available()<60:
        event(name,'deferred',reason='time budget',split=split)
        return
    if not (out/'train.json').exists() and shutil.disk_usage('.').free < (13<<30):
        event(name,'deferred',reason='disk reserve',split=split)
        return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),FAST=os.environ.get('FAST','0'))
    if get(out/'config.json')['base'].endswith('6.7b-base'):
        env.update(GEN_BATCH='6',FAST='0')
    with (out/'worker.log').open('a') as f:
        for attempt in range(2):
            code=subprocess.call([sys.executable,'-u','worker.py',name,split],env=env,stdout=f,stderr=subprocess.STDOUT)
            if code==0:break
            if not (out/'train.json').exists():break
            env.update(FAST='0',GEN_BATCH='12')
    with lock:status()

def phase(tag,configs=None,tasks=None):
    if configs:
        for c in configs:
            if not (Path('runs')/c['name']/'config.json').exists():store(c)
        tasks=[(c['name'],'screen') for c in configs]
    if not tasks:return
    state=get('experiment_queue.yaml',{})
    state[tag]=tasks
    dump('experiment_queue.yaml',state)
    q=queue.Queue()
    for task in tasks:q.put(task)
    def lane(gpu):
        while True:
            try:name,split=q.get_nowait()
            except queue.Empty:return
            try:launch(gpu,name,split)
            except Exception as e:
                event(name,'failed',split=split,error=str(e))
                traceback.print_exc()
    print(time.ctime(),tag,tasks,flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(lane,[0,1]))
    status()

def screening():
    # B2 and B3 controls matched to their original 1.8M-token baselines.
    def trial(n,t='B2',**kw):return config(n,task=t,tokens=1800000,**kw)
    wave=[trial('weight'+str(i),weight=i) for i in [2,4,8]]
    wave+=[trial('null'+str(n),'B3',null=n/100) for n in [0,10,30]]
    wave+=[trial('sameOnly','B3',null=0,cross=0),trial('reverse','B3',reverse=.3),
           trial('high','B3',high=.8),trial('lr10',lr=1e-5),trial('lr50',lr=5e-5)]
    if (Path('runs/clean_B1full/model/model.safetensors')).exists():
        wave.append(trial('stage2',init='runs/clean_B1full/model'))
    wave.extend([trial('beforeEdits','B4'),trial('mixture',mix=True)])
    wave.extend(trial('quota'+str(i),'B3',null=i/100,quota=True,batch=10) for i in (0,10,20,30))
    phase('ablation',wave)
    # Choose one full-output and one compact family by the same validation utility.
    pool=[c['name'] for c in wave if c['name']!='null30']+NAMES
    shortlist=decision('shortlist',lambda:ranked(names=pool))
    def top(compact):
        return next((r['name'] for r in shortlist if (r['task']=='B3')==compact and r['task']!='B1'),None)
    def scale(name,parent,**changes):
        cfg=get('runs/'+parent+'/config.json')
        return dict(cfg,name=name,tokens=9500000,passes=2)|changes
    f,b=top(False),top(True)
    second=[]
    if f:
        second.extend([scale('longFull',f),scale('longFullHigh',f,high=.7,reverse=.2)])
    if b:
        second.extend([scale('longCompact',b),scale('longCompactHigh',b,high=.7,reverse=.2)])
    if available()>13500:
        second.extend([config('longWindow','B2',tokens=7500000,context=8192,weight=4,gc=True,micro=8200),
                       config('stageLong','B2',tokens=9500000,weight=4,init='runs/clean_B1full/model') if Path('runs/clean_B1full/train.json').exists() else config('stageLong','B2',tokens=9500000,weight=4)])
    phase('long',second)
    names=pool+[c['name'] for c in second]
    if available()>13000:
        front=decision('after_long',lambda:ranked(names=names))
        longer=[]
        for r in front:
            if r['task']=='B1' or any((c['task']=='B3')==(r['task']=='B3') for c in longer):continue
            c=scale('scale_'+r['name'],r['name'],passes=4,tokens=27500000)
            longer.append(c)
            if len(longer)==2:break
        phase('scale',longer)
        names.extend(c['name'] for c in longer)
    # Capacity check only when earlier experiments failed to recover many exact patches.
    if available()>13500 and Path(BASE.replace('1.3b','6.7b')).is_dir():
        frontier=decision('capacity',lambda:ranked(names=names))
        if frontier and get('runs/'+frontier[0]['name']+'/screen.metrics.json')['strict']['positive']['patch_em']<.2:
            big=[config('capacity_'+task,task,rank=16,base=BASE.replace('1.3b','6.7b'),
                        micro=3400,gc=True,tokens=1800000,weight=1) for task in ['B2','B3']]
            phase('capacity',big)
            names.extend(c['name'] for c in big)
    # Controlled initialization comparisons. Never inspect original holdout scores here.
    extra=[]
    compact='scale_longCompactHigh'
    full='scale_stageLong'
    domain='/home/jiang/share/model/llm4decompile-1.3b-v1.5'
    if available()>14200 and Path(domain).is_dir() and shutil.disk_usage('.').free>26*(1<<30):
        for parent,alias in ((compact,'domainCompact'),(full,'domainFull')):
            if not Path('runs',parent,'train.json').exists():continue
            recipe=get(Path('runs')/parent/'config.json')
            recipe.pop('init',None)
            extra.append(dict(recipe,name=alias,base=domain))
        if all(Path('runs',p,'train.json').exists() for p in (compact,full)):
            for parent,name in [(full,'bridge'),(compact,'continueCompact')]:
                extra.append(scale(name,compact,init='runs/'+parent+'/model',lr=1e-5,seed=457,passes=2))
    if extra:phase('transfer',extra)
    names.extend(n for n in ['domainCompact','domainFull','bridge','continueCompact'] if Path('runs',n,'screen.metrics.json').exists())
    # Freeze a matched continuation contrast before any full validation/test requests.
    def continuations():
        if available()<13500 or shutil.disk_usage('.').free<28*(1<<30):return []
        runs=[]
        for focus in (True,False):
            for parent in ('domainCompact','domainFull'):
                if not Path('runs',parent,'screen.metrics.json').exists():continue
                cfg=get(Path('runs')/parent/'config.json')
                recipe=dict(cfg,name=('focus_' if focus else 'matched_')+parent,
                            init='runs/'+parent+'/model',lr=1e-5,seed=1271,
                            tokens=32000000,passes=5,repeat=True,batch=10,
                            quota=True,reverse=.25,high=.7,cross=.92 if focus else .55)
                runs.append(recipe)
        return runs
    recipes=decision('continuations',continuations)
    if recipes:phase('continuations',recipes)
    names.extend(c['name'] for c in recipes)
    return names

def main():
    # During the first session the six baseline jobs were already started.
    while True:
        live=subprocess.run(['tmux','list-windows','-t','patchdec-v2','-F','#{window_name}'],capture_output=True,text=True).stdout.split()
        if not any(x in live for x in ['base0','base1']):break
        status()
        time.sleep(45)
    phase('overfit',tasks=[(n,'mini') for n in ('clean_fit0','clean_fit16','clean_fit64')])
    if max(get('runs/'+n+'/mini.metrics.json',{}).get('strict',{}).get('all',{}).get('line_f1',0) or 0 for n in ('clean_fit0','clean_fit16','clean_fit64'))<.90:
        raise RuntimeError('overfit gate failed')
    phase('baseline',tasks=[(n,'screen') for n in NAMES])
    names=screening()
    def finalists():
        leaders=ranked(names=names)
        if not leaders:raise RuntimeError('no successful screening run')
        chosen=[leaders[0]]
        for r in leaders:
            if (r['task']=='B3')!=(leaders[0]['task']=='B3'):
                chosen.append(r)
                break
        # Preserve a DeepSeek-only control and the strongest model by high-opt F1.
        if available()>11500:
            ds=next((r for r in leaders if get(Path(r['checkpoint']).parent/'config.json')['base']==BASE),None)
            high=max(leaders,key=lambda r:get(Path(r['checkpoint']).parent/'screen.metrics.json')['strict']['high']['token_f1'] or 0)
            for r in [ds,high]:
                if r and r not in chosen:chosen.append(r)
        for r in leaders:
            if len(chosen)>= (6 if available()>13500 else 4 if available()>9000 else 2):break
            if r not in chosen:chosen.append(r)
        return chosen
    chosen=decision('finalists',finalists)
    phase('development',tasks=[(r['name'],'dev_cases') for r in chosen])
    final=decision('frozen_selection',lambda:ranked('dev_cases',[r['name'] for r in chosen]))
    if not final:raise RuntimeError('No full development evaluation completed. Increase BUDGET_SECONDS to resume.')
    best=final[0]['name']
    complete=next((r['name'] for r in final if r['task']!='B3'),None)
    tasks=[(best,k) for k in ('legacy24','test_cases','original_test','matrix','original_validation')]
    if complete and complete!=best:tasks.extend((complete,k) for k in ('legacy24','test_cases'))
    phase('heldout',tasks=tasks)
    for n in {best,complete}-{None}:
        folder=Path('runs')/n
        for split in ('legacy24','test_cases','original_test'):
            if (folder/(split+'.metrics.json')).exists() and get(folder/'config.json')['task']!='B3' and available()>180:
                with (folder/'rich.log').open('a') as f:
                    subprocess.call([sys.executable,'score.py',str(folder),split,'--rich'],stdout=f,stderr=subprocess.STDOUT)
    unfinished=[(n,s) for n,s in tasks if not Path('runs',n,s+'.metrics.json').exists()]
    dump('reports/done.json',dict(time=time.time(),unfinished=unfinished,best=best))
    status()

if __name__=='__main__':
    with open('reports/scheduler.lock','w') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
