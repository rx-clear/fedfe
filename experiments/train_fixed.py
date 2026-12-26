"""Fixed-scale reference for the three ten-class tasks, without clipping."""
from fedfe.core.backend import md, np, model, study, opts
from fedfe.datasets import vision
from fedfe.range_check.policy import encode, MINIMUM
from pathlib import Path
from fedfe.paths import RUNS
from fedfe.sources import REV
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import pandas as pd
import time, argparse, json

def run(job):
    ds,seed,rounds=job
    sites,h0,p0,w=vision.init_vision(ds,seed)
    results=[];logs=[]
    for scale in [512,64]:
        head,private=h0,p0
        rej=0;commits=0
        info=dict(dataset=ds,seed=seed,scale=scale,limit=31,split='non_iid')
        for t in range(1,rounds+1):
            delta,candidates=vision.update10(sites,head,private)
            q=encode(delta,scale)
            with patch.object(study,'LIMIT',31),patch.object(study,'SCALE',scale), \
                 patch.object(study,'submit_changes',lambda *_:(delta,candidates)), \
                 patch.object(study,'quantize',lambda z:encode(z,scale)):
                nh,states,ok=study.step_model(sites,head,private,w,'personal_q',seed,t,opts,'clean',np.zeros(5,bool))
            md.verify(np.array_equal(np.abs(q).max(axis=1)<=31,ok),'Fixed range')
            committed=bool(ok.sum()>=MINIMUM)
            rej+=int((~ok).sum())
            logs.append(dict(**info,round=t,rejected=int((~ok).sum()),committed=int(committed),
                         included_ids=study.site_ids(ok) if committed else '',max_abs_q=int(abs(q).max()),
                         aggregate_weight=int(w[ok].sum()) if committed else 0))
            if not committed:
                md.verify(nh is head and states is private,'Unexpected commit')
                break
            md.verify(np.allclose(nh,head+((w[ok]@q[ok])/(scale*w[ok].sum())).reshape(head.shape),rtol=0,atol=1e-13),'Fixed weight')
            head,private=nh,states
            commits=t
        acc=f1=common_acc=common_f1=None
        if commits==rounds:
            m,common_acc,common_f1,_=vision.evaluate10(sites,head,private)
            acc=100*m['accuracy'];f1=100*m['macro_f1']
        else:md.verify(scale==512,'Unexpected stop at 64')
        results.append(dict(**info,completed_rounds=commits,attempts=t,submitted=5*t,
                  status='completed' if commits==rounds else 'insufficient_contributors',
                  rejected=rej,eval_split='test',accuracy_pct=acc,macro_f1_pct=f1,
                  common_accuracy_pct=common_acc,common_macro_f1_pct=common_f1))
    return results,logs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=vision.FILES,default=list(vision.FILES))
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(101,131)))
    p.add_argument('--rounds',type=int,default=50)
    p.add_argument('--out',type=Path,default=RUNS/'fixed_rerun')
    a=p.parse_args()
    if min(a.seeds)<0 or min(a.workers,a.rounds)<1 or len(set(a.datasets))!=len(a.datasets) or len(set(a.seeds))!=len(a.seeds):
        p.error('Invalid settings or duplicate arguments.')
    for ds in a.datasets:
        vision.ensure(ds)
        out=a.out/ds
        out.mkdir(exist_ok=False,parents=True)
        cfg=dict(dataset=ds,scales=[512,64],limit=31,workers=a.workers,seeds=a.seeds,rounds=a.rounds,
                 source_commit=REV,client_clipping=False,server_check=True,split='non_iid',alpha=.5,minimum=4)
        (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        vision.pools(ds)
        summary=[]; detail=[]; start=time.monotonic()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for i,(runs,rows) in enumerate(pool.map(run,[(ds,k,a.rounds) for k in a.seeds]),1):
                summary.extend(runs);detail.extend(rows)
                if i%2==0 or i==len(a.seeds):
                    pd.DataFrame(summary).to_csv(out/'runs.csv',index=False,encoding='utf-8-sig')
                    pd.DataFrame(detail).to_csv(out/'rounds.csv',index=False,encoding='utf-8-sig')
                    print(ds,i,len(a.seeds),round(time.monotonic()-start,1),flush=True)
        vision.pools.cache_clear()
        (out/'FINISHED.txt').write_text('Completed sweep\n')
if __name__=='__main__':main()
