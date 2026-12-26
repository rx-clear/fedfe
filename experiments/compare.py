"""Paired training on the six frozen FedFE partitions. No clipping or artificial failures."""
from fedfe.core.backend import md,np,init
from fedfe.datasets import vision
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from fedfe.paths import RUNS
from fedfe.sources import REV
import pandas as pd
import argparse,time,json,os
from fedfe.datasets.meddata import verify
from fedfe.paths import RESULTS
from fedfe.baselines.comparison import (
    ALT, JOINT, METHODS, MU, aggregate, dynamic_binary, metrics, params, pred, steps,
)

TASKS = list(vision.FILES) + list(md.SETS)


def simulate(job):
    ds,seed,nr=job
    color=ds in vision.FILES
    sites,h,s,w=vision.init_vision(ds,seed) if color else init(ds,'non_iid',seed)
    ref=pd.read_csv(RESULTS/'dynamic'/ds/'sites.csv')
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
    ap.add_argument('--out',type=Path,default=RUNS/'rerun')
    a=ap.parse_args()
    if min(a.rounds,a.workers)<1 or len(set(a.seeds))!=len(a.seeds) or not set(a.seeds)<=set(range(101,131)):ap.error('Use a positive budget and unique paired seeds 101 to 130.')
    for ds in a.datasets:
        vision.ensure(ds)
        out=a.out/ds;out.mkdir(exist_ok=False,parents=True)
        cfg=dict(dataset=ds,rounds=a.rounds,seeds=a.seeds,workers=a.workers,methods=list(METHODS),
          joint=list(JOINT),joint_steps=3,lr=.1,mu=MU,alternating=list(ALT),encoder_steps=1,encoder_lr=.10,head_steps=3,
          head_lr=.15,partition='non_iid',alpha=.5,clients=5,clipping=False,seeded_source=REV,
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
