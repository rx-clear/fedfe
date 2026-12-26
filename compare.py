"""Paired training on the six frozen FedFE partitions. No clipping or artificial failures."""
from backend import md,np,model,init
import vision
from policy import first_fit,select,encode,PROFILES
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
import argparse,time,json,os
from meddata import verify
ROOT=Path(__file__).parent.resolve()
TASKS=list(vision.FILES)+list(md.SETS)
JOINT=('FedAvg','FedProx')
ALT=('Local','FedRep','FloatHead','MatchedAvg')
METHODS=JOINT+ALT
MU=.1
def params(h,states,dtype):
    return [(h.astype(dtype),*(a.astype(dtype) for a in s)) for s in states]

def aggregate(models,w,method):
    # Parameters in H, A, a, b order. Never modify a shared array in place.
    shared={'Local':(), 'FedRep':(1,2), 'FloatHead':(0,)}.get(method,(0,1,2,3))
    means={j:np.average(np.stack([s[j] for s in models]),axis=0,weights=w).astype(models[0][j].dtype)
           for j in shared}
    return [tuple(means.get(j,x) for j,x in enumerate(p)) for p in models]

def gradient(z,h,b,y):
    g=model.prob(z@h+b)
    if h.shape[1]==1:g[:,0]-=y
    else:g[np.arange(len(y)),y]-=1
    g/=len(y)
    return g

def steps(x,y,starts,mu=MU):
    """Stack independent encoder matrices for BLAS. Each loss uses only its own columns."""
    current=starts.copy()
    for t in range(3):
        names=list(starts) if t==0 else list(JOINT)
        parts=[current[m] for m in names]
        allz=x@np.concatenate([a for h,a,c,b in parts],axis=1)
        dz=np.empty_like(allz)
        rest=[]
        for j,(m,(h,a,c,b)) in enumerate(zip(names,parts)):
            sl=slice(16*j,16*(j+1))
            z=np.tanh(allz[:,sl]+c)
            if m in JOINT:
                g=gradient(z,h,b,y)
                dh=z.T@g
                db=g.sum(axis=0)
                nh=h-.10*dh
                nb=b-.10*db
            else:
                nh,nb=h,b
                for _ in range(3):
                    g=gradient(z,nh,nb,y)
                    nh=nh-.15*(z.T@g)
                    nb=nb-.15*g.sum(axis=0)
                g=gradient(z,nh,nb,y)
            v=(g@(h if m in JOINT else nh).T)*(1-z*z)
            dz[:,sl]=v
            rest.append((nh,c-.10*v.sum(axis=0),nb))
        grad=x.T@dz
        for j,(m,(h,a,c,b)) in enumerate(zip(names,parts)):
            nh,nc,nb=rest[j]
            new=(nh,a-.10*grad[:,16*j:16*(j+1)],nc,nb)
            if m=='FedProx' and mu:
                new=tuple(v-(.10*mu)*(old-anchor) for v,old,anchor in zip(new,current[m],starts[m]))
            current[m]=new
    return current

def cm_scores(cm):
    v=cm.diagonal()
    return (float(v.sum()/cm.sum()*100),float(np.mean(2*v/np.maximum(cm.sum(0)+cm.sum(1),1))*100))

def pred(x,p):
    h,a,c,b=p
    logits=np.tanh(x@a+c)@h+b
    return (logits[:,0]>=0).astype(int) if logits.shape[1]==1 else np.argmax(logits,axis=1)

def metrics(sites,models,global_only=False):
    nc=max(2,models[0][0].shape[1])
    def confusion(i,j):
        _,_,x,y=sites[j]
        p=pred(x,models[i])
        return np.bincount(nc*y+p,minlength=nc*nc).reshape(nc,nc)
    local=[confusion(i,i) for i in range(5)]
    pool=sum(local)
    if global_only:common=[pool]*5
    else:common=[sum(local[i] if i==j else confusion(i,j) for j in range(5)) for i in range(5)]
    la=np.array([cm_scores(a)[0] for a in local])
    avg,avg_f=np.mean([cm_scores(a) for a in common],axis=0)
    acc,f1=cm_scores(pool)
    return dict(accuracy_pct=acc,macro_f1_pct=f1,common_accuracy_pct=avg,common_macro_f1_pct=avg_f,
                min_site_pct=la.min(),mean_site_pct=la.mean()),local,common

def dynamic_binary(sites,h,states,w,rounds):
    for _ in range(rounds):
        d,s=model.local_updates(sites,h,states)
        j=select([first_fit(u) for u in d],5)
        scale,limit=PROFILES[j-1]
        q=encode(d,scale)
        verify(np.max(np.abs(q))<=limit,'Unexpected rejection')
        h=h+((w@q)/(w.sum()*scale)).reshape(h.shape)
        states=s
    return [(h,*st) for st in states]

def simulate(job):
    ds,seed,nr=job
    color=ds in vision.FILES
    sites,h,s,w=vision.init_vision(ds,seed) if color else init(ds,'non_iid',seed)
    ref=pd.read_csv(ROOT/'results'/ds/'sites.csv')
    ref=ref[ref.seed.eq(seed)].set_index('client')
    nc=10 if color else 2
    for i,(_,y,_,ty) in enumerate(sites,1):
        for yy,tag in [(y,'train_counts'),(ty,'eval_counts')]:
            verify(ref.loc[i,tag]==' '.join(map(str,np.bincount(yy,minlength=nc))),'Different split')
    dtype=np.float32 if color else np.float64
    initial=params(h,s,dtype)
    groups={m:initial for m in METHODS}
    curve=[]
    for t in range(1,nr+1):
        out=[steps(x,y,{m:g[i] for m,g in groups.items()}) for i,(x,y,_,_) in enumerate(sites)]
        for m in groups:
            groups[m]=aggregate([site[m] for site in out],w,m)
        if t in (1,10,25,nr):
            for m,ps in groups.items():
                verify(all(np.isfinite(v).all() for p in ps for v in p),'Non-finite parameter')
                total=sum((pred(data[2],p)==data[3]).sum() for data,p in zip(sites,ps))
                curve.append(dict(dataset=ds,seed=seed,method=m,round=t,accuracy_pct=100*total/sum(len(x[3]) for x in sites)))
    if not color:
        groups['Dynamic5']=dynamic_binary(sites,h,s,w,nr)
    score=[];matrix=[]
    for m,g in groups.items():
        r,l,c=metrics(sites,g,m in ('FedAvg','FedProx','MatchedAvg'))
        meta=dict(dataset=ds,seed=seed,method=m)
        score.append(dict(**meta,rounds=nr,**r))
        for i,(a,b) in enumerate(zip(l,c),1):
            matrix.append(dict(**meta,client=i,assigned=' '.join(map(str,a.ravel())),common=' '.join(map(str,b.ravel()))))
    return score,matrix,curve

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets',nargs='+',choices=TASKS,default=TASKS)
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--seeds',nargs='+',type=int,default=list(range(101,131)))
    ap.add_argument('--rounds',type=int,default=50)
    ap.add_argument('--out',type=Path,default=Path('rerun'))
    a=ap.parse_args()
    if min(a.rounds,a.workers)<1 or len(set(a.seeds))!=len(a.seeds) or not set(a.seeds)<=set(range(101,131)):ap.error('Use a positive budget and unique paired seeds 101 to 130.')
    for ds in a.datasets:
        vision.ensure(ds)
        out=a.out/ds;out.mkdir(exist_ok=False,parents=True)
        cfg=dict(dataset=ds,rounds=a.rounds,seeds=a.seeds,workers=a.workers,methods=list(METHODS),
          joint=list(JOINT),joint_steps=3,lr=.1,mu=MU,alternating=list(ALT),encoder_steps=1,encoder_lr=.10,head_steps=3,
          head_lr=.15,partition='non_iid',alpha=.5,clients=5,clipping=False,seeded_source=md.COMMIT,
          dtype='float32' if ds in vision.FILES else 'float64',numpy=np.__version__)
        (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        if ds in vision.FILES:vision.pools(ds)
        start=time.monotonic()
        logs=[[],[],[]]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for k,result in enumerate(pool.map(simulate,[(ds,i,a.rounds) for i in a.seeds]),1):
                for rows,chunk,name in zip(logs,result,['runs','matrices','curves']):
                    rows.extend(chunk)
                    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
                print(ds,k,len(a.seeds),round(time.monotonic()-start,1),result[0][0]['seed'],[round(v['accuracy_pct'],2) for v in result[0]],flush=True)
        (out/'finished.txt').write_text('OK\n')
        vision.pools.cache_clear()

if __name__=='__main__':main()
