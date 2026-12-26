"""Retry sensitivity of Dynamic5 at 20% outages. Score both endpoints on one trajectory."""
from fedfe.core.backend import np, model, md, init
from fedfe.datasets import vision
from fedfe.datasets.meddata import verify
from fedfe.baselines.comparison import metrics
from fedfe.recovery.dropout import availability
from fedfe.range_check.policy import select, first_fit, PROFILES, encode
from pathlib import Path
from fedfe.paths import RUNS
import pandas as pd
import json,time,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed

TASKS = list(vision.FILES) + list(md.SETS)


def retry(job):
    ds,seed=job
    multi=ds in vision.FILES
    sites,h,states,w=vision.init_vision(ds,seed) if multi else init(ds,'non_iid',seed)
    mask=availability(seed,20,2000)
    rounds=0
    scores=[];audit=[];matrices=[]
    meta=dict(dataset=ds,seed=seed,drop_pct=20,method='Dynamic5')
    for t,online in enumerate(mask,1):
        ids=np.flatnonzero(online)
        j=0;peak=0
        if len(ids)>=4:
            local=[sites[i] for i in ids]
            private=[states[i] for i in ids]
            d,candidates=(vision.update10 if multi else model.local_updates)(local,h,private)
            j=select([first_fit(x) for x in d],5)
            sc,b=PROFILES[j-1]
            q=encode(d,sc)
            peak=int(abs(q).max())
            verify(peak<=b and np.isfinite(d).all(),'Range')
            h=h+((w[ids]@q)/(sc*w[ids].sum())).reshape(h.shape)
            for i,new in zip(ids,candidates):states[i]=new
            rounds+=1
        audit.append(dict(**meta,attempt=t,online=''.join('1' if v else '0' for v in online),commits=rounds,profile=j,peak=peak))
        if t==50 or rounds==50:
            vals,a,c=metrics(sites,[(h,*s) for s in states])
            for label,condition in [('attempt50',t==50),('commit50',rounds==50)]:
                if condition:
                    scores.append(dict(**meta,endpoint=label,attempts=t,commits=rounds,**vals))
                    for i,(l,g) in enumerate(zip(a,c),1):
                        matrices.append(dict(**meta,endpoint=label,client=i,assigned=' '.join(map(str,l.ravel())),common=' '.join(map(str,g.ravel()))))
        if rounds==50:break
    verify(rounds==50 and len(scores)==2,'Retry cap unexpectedly exceeded')
    return scores,audit,matrices
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=RUNS/'retry_rerun')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--datasets',nargs='+',choices=TASKS,default=TASKS)
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(101,111)))
    a=p.parse_args()
    if a.workers<1 or len(set(a.seeds))!=len(a.seeds) or not set(a.seeds)<=set(range(101,131)):p.error('Bad arguments')
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'config.json').write_text(json.dumps(dict(seeds=a.seeds,datasets=a.datasets,rate=20,workers=a.workers,quorum=4,target=50),indent=2)+'\n')
    logs=[[],[],[]]
    for ds in a.datasets:
        vision.ensure(ds)
        if ds in vision.FILES:vision.pools(ds)
        start=time.monotonic()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            fs=[pool.submit(retry,(ds,s)) for s in a.seeds]
            for f in as_completed(fs):
                data=f.result()
                for group,rows in zip(logs,data):group.extend(rows)
                print(ds,data[0][0]['seed'],round(time.monotonic()-start,1),data[0][1]['attempts'],[round(k['accuracy_pct'],3) for k in data[0]],flush=True)
        for rows,name,ext in zip(logs,['runs','rounds','matrices'],[['endpoint'],['attempt'],['endpoint','client']]):
            pd.DataFrame(rows).sort_values(['dataset','seed']+ext).to_csv(a.out/(name+'.csv'),index=False)
        vision.pools.cache_clear()
    (a.out/'finished.txt').write_text('OK\n')
if __name__=='__main__':main()
