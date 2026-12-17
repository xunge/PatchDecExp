from formats import *
def config(name,task='B2',rank=0,lr=None,mini=False,tokens=0,steps=100000,**extra):
    c=dict(revision=2,name=name,base=BASE,task=task,rank=rank,lr=lr or (.0002 if rank else .00002),
           mini=mini,tokens=tokens,steps=steps,batch=8 if mini else 6,seed=128,weight=1,
           micro=6500,context=4096,null=.20,cross=.55,reverse=0,high=0)
    return c|extra
def store(c):
    root=Path('runs')/c['name']
    root.mkdir(parents=True,exist_ok=True)
    cfg=root/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=c:raise RuntimeError('config already exists')
    dump(cfg,c)
    return root
if __name__=='__main__':
    for rank in [16,64,0]:
        store(config('clean_fit'+str(rank),rank=rank,mini=True,steps=96,lr=.0004 if rank else .00005))
    for n,task,r in [('B2full','B2',0),('B3full','B3',0),('B1full','B1',0),('B5full','B5',0),('B2r16','B2',16),('B2r64','B2',64)]:
        store(config('clean_'+n,task,rank=r,tokens=1800000))
