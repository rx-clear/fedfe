"""Paired five-client availability experiments. Budget = 50 contact opportunities."""
from compare import np,params,metrics,aggregate,steps,verify,TASKS,ROOT,vision,init,md
from policy import first_fit,select,encode,PROFILES
from pathlib import Path
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import pandas as pd
METHODS=['FedAvg','FedProx','FedRep','Dynamic5']
RATES=[0,10,20,30,40,50]
def availability(seed,p,n=50):
    return np.random.default_rng([20261225,seed,447]).random((n,5))>=p/100
def round_step(sites,groups,w,online):
    ids=np.flatnonzero(online)
    if len(ids)<4:return groups,0,0
    inputs={}
    for i in ids:
        current={m:g[i] for m,g in groups.items()}
        h,*state=current['Dynamic5']
        current['Dynamic5']=(h.astype(state[0].dtype),*state)
        x,y,_,_=sites[i]
        inputs[i]=steps(x,y,current)
    active=w[ids]
    result={}
    for method in METHODS[:3]:
        avg=aggregate([inputs[i][method] for i in ids],active,method)
        if method!='FedRep':
            result[method]=[avg[0]]*5
        else:
            a,c=avg[0][1:3]
            result[method]=[(inputs[i][method][0] if online[i] else g[0],a,c,
                             inputs[i][method][3] if online[i] else g[3])
                            for i,g in enumerate(groups[method])]
    h=groups['Dynamic5'][0][0]
    ds=np.stack([(inputs[i]['Dynamic5'][0]-h.astype(inputs[i]['Dynamic5'][0].dtype)).ravel()
                 for i in ids]).astype(np.float64)
    verify(np.max(np.abs(ds))<=.450001,'Bad dynamic update')
    j=select([first_fit(d) for d in ds],5)
    verify(j is not None,'Invalid profile')
    sc,limit=PROFILES[j-1]
    q=encode(ds,sc)
    check=np.max(np.abs(q),axis=1)<=limit
    verify(check.all() and len(check)>=4,'Unexpected range rejection')
    head=h+((active@q)/(active.sum()*sc)).reshape(h.shape)
    result['Dynamic5']=[(head,*(inputs[i]['Dynamic5'][1:] if online[i] else v[1:]))
                        for i,v in enumerate(groups['Dynamic5'])]
    return result,j,int(np.max(np.abs(q)))
def simulate(job):
    ds,seed,rate,n=job
    is10=ds in vision.FILES
    sites,h,s,w=vision.init_vision(ds,seed) if is10 else init(ds,'non_iid',seed)
    ref=pd.read_csv(ROOT/'results'/ds/'sites.csv')
    ref=ref[ref.seed==seed].set_index('client')
    for i,(_,y,_,v) in enumerate(sites,1):
        for yy,tag in [(y,'train_counts'),(v,'eval_counts')]:
            verify(' '.join(map(str,np.bincount(yy,minlength=10 if is10 else 2)))==ref.loc[i,tag],'Partition mismatch')
    start=params(h,s,np.float32 if is10 else np.float64)
    groups={m:start for m in METHODS}
    groups['Dynamic5']=[(h,*st) for st in s]
    mask=availability(seed,rate,n)
    meta=dict(dataset=ds,seed=seed,drop_pct=rate)
    rounds=[];runs=[];mats=[]
    for t,online in enumerate(mask,1):
        before=groups
        groups,j,max_q=round_step(sites,before,w,online)
        ok=int(online.sum()>=4)
        verify(ok==int(j>0) and (ok or groups is before),'Illegal commit')
        rounds.append(dict(**meta,attempt=t,online=''.join('1' if b else '0' for b in online),
                 n_online=int(online.sum()),commit=ok,committed_mass=int(w[online].sum())*ok,
                 dynamic_profile=j,max_abs_q=max_q,range_rejections=0))
    commits=int((mask.sum(axis=1)>=4).sum())
    for m,g in groups.items():
        verify(all(np.isfinite(v).all() for p in g for v in p),'Nonfinite weights')
        scores,own,common=metrics(sites,g,m in ('FedAvg','FedProx'))
        runs.append(dict(**meta,method=m,eval_split='test' if is10 else 'validation',attempts=n,
               commits=commits,missed_links=int((~mask).sum()),**scores))
        for i,(a,b) in enumerate(zip(own,common),1):
            mats.append(dict(**meta,method=m,client=i,assigned=' '.join(map(str,a.ravel())),common=' '.join(map(str,b.ravel()))))
    return runs,rounds,mats
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=TASKS,default=TASKS)
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(101,111)))
    p.add_argument('--rates',nargs='+',type=int,default=RATES)
    p.add_argument('--attempts',type=int,default=50)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--out',type=Path,default=Path('drop_rerun'))
    a=p.parse_args()
    if (min(a.workers,a.attempts)<1 or not set(a.seeds)<=set(range(101,131)) or not set(a.rates)<=set(range(101))
        or any(len(set(x))!=len(x) for x in (a.seeds,a.rates,a.datasets))):p.error('Bad or duplicate arguments')
    for ds in a.datasets:
        vision.ensure(ds)
        out=a.out/ds
        out.mkdir(exist_ok=False,parents=True)
        cfg=dict(dataset=ds,methods=METHODS,rates=a.rates,seeds=a.seeds,attempts=a.attempts,
           clients=5,quorum=4,scenario='preflight_unavailable',non_iid_alpha=.5,mu=.1,no_clipping=True,
           seed_entropy=[20261225,'seed',447],workers=a.workers,numpy=np.__version__,source=md.COMMIT)
        (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        if ds in vision.FILES:vision.pools(ds)
        start=time.monotonic()
        jobs=[(ds,seed,rate,a.attempts) for seed in a.seeds for rate in a.rates]
        results=[[],[],[]]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(simulate,j) for j in jobs]
            for i,future in enumerate(as_completed(futures),1):
                run=future.result()
                for log,data in zip(results,run):log.extend(data)
                a1=run[0][0]
                print(ds,i,len(jobs),round(time.monotonic()-start,1),a1['seed'],a1['drop_pct'],a1['commits'],[round(u['accuracy_pct'],3) for u in run[0]],flush=True)
                if i%3==0 or i==len(jobs):
                    for rows,name,extra in zip(results,['runs','rounds','matrices'],[['method'],['attempt'],['method','client']]):
                        pd.DataFrame(rows).sort_values(['seed','drop_pct']+extra).to_csv(out/(name+'.csv'),index=False)
        (out/'finished.txt').write_text('OK\n')
        vision.pools.cache_clear()
if __name__=='__main__':main()
