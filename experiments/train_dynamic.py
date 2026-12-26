"""Clean FedFE simulation. No clipping, no injected values, no change to upstream files."""
from fedfe.core.backend import md,init,np,model,study,opts
from fedfe.range_check.policy import first_fit,select,encode,PROFILES,MINIMUM
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
from fedfe.paths import RUNS
from fedfe.sources import REV
from datetime import datetime
import argparse, json, sys, time
from fedfe.datasets import vision
import pandas as pd


def train(job):
    ds,seed,target,rounds=job
    multi=ds in vision.FILES
    sites,h,states,w=vision.init_vision(ds,seed) if multi else init(ds,'non_iid',seed)
    client_stats=[]
    for i,(_,y,_,testy) in enumerate(sites,1):
        nc=10 if multi else 2
        client_stats.append(dict(dataset=ds,seed=seed,client=i,n_train=len(y),n_eval=len(testy),
          train_counts=' '.join(map(str,np.bincount(y,minlength=nc))),
          eval_counts=' '.join(map(str,np.bincount(testy,minlength=nc)))))
    check=md.verify
    check(model.N==5 and study.MINIMUM==MINIMUM==4 and study.VARIANTS['personal_q'].checked,'Receiver settings')
    meta=dict(dataset=ds,seed=seed,target=target)
    rows=[]
    for t in range(1,rounds+1):
        # Train once, then reuse exactly these updates when the profile is set.
        delta,candidates=(vision.update10 if multi else model.local_updates)(sites,h,states)
        check(np.max(np.abs(delta))<=3*.15+1e-6,'Update exceeded model-specific bound')
        reports=[first_fit(d) for d in delta]
        j=select(reports,target)
        if j is None:
            raise RuntimeError('Fewer than four clients can participate in preflight')
        scale,limit=PROFILES[j-1]
        # The upstream receiver recomputes the range check on the actual encoded values.
        def reuse(*_):
            return delta,candidates
        def quantize(changes):
            return encode(changes,scale)
        with patch.object(study,'LIMIT',limit), patch.object(study,'SCALE',scale), \
             patch.object(study,'submit_changes',reuse),patch.object(study,'quantize',quantize):
            hn,sn,ok=study.step_model(sites,h,states,w,'personal_q',seed,t,opts,
                                       'clean',np.zeros(model.N,dtype=bool))
        q=encode(delta,scale)
        check(np.array_equal(np.abs(q).max(axis=1)<=limit,ok),'Unexpected acceptance')
        check(np.array_equal(np.asarray(reports)<=j,ok),'Reports disagree with range check')
        check(int(ok.sum())>=target,'Clean data failed to reach target')
        if j>1:
            prev_s,prev_b=PROFILES[j-2]
            count_prev=int(np.sum(np.abs(encode(delta,prev_s)).max(axis=1)<=prev_b))
        else:
            count_prev=0
        check(count_prev<target,'A narrower profile would have sufficed')
        check(all(sn[i] is states[i] for i in np.flatnonzero(~ok)),'Rejected state changed')
        mass=int(w[ok].sum())
        expected=h+(w[ok]@q[ok]/(mass*scale)).reshape(h.shape)
        check(np.allclose(hn,expected,atol=1e-13,rtol=0),'Aggregate mismatch')
        error=np.abs(q[ok]/scale-delta[ok])
        check(error.max()<=.5/scale+1e-13,'Quantization error')
        rows.append(dict(**meta,round=t,profile=j,scale=scale,limit=limit,
                         decoded_limit=limit/scale,number_at_previous_profile=count_prev,
                         n_included=int(ok.sum()),rejected=int((~ok).sum()),
                         included_ids=study.site_ids(ok),accepted_train_count=mass,training_count=int(w.sum()),
                         max_abs_q=int(np.abs(q).max()),max_abs_accepted=int(np.abs(q[ok]).max()),
                         mean_abs_rounding_error=error.mean()))
        h,states=hn,sn
    common_acc=common_f1=None
    confusion=[]
    if multi:
        score,common_acc,common_f1,cm=vision.evaluate10(sites,h,states)
        for label,counts in enumerate(cm):
            confusion.append(dict(**meta,true_label=label,**{'pred_'+str(i):int(v) for i,v in enumerate(counts)}))
    else:
        score=model.evaluate(sites,h,states)
    final=dict(**meta,eval_split='test' if multi else 'validation',head_size=h.size,
           n_train=int(w.sum()),n_eval=sum(len(d[3]) for d in sites),classes=10 if multi else 2,
           common_accuracy_pct=common_acc,common_macro_f1_pct=common_f1,
           completed_rounds=len(rows),submissions=len(rows)*len(sites),
           rejected=sum(x['rejected'] for x in rows),accuracy_pct=100*score['accuracy'],
           macro_f1_pct=100*score['macro_f1'])
    return rows,final,client_stats,confusion


def run_dataset(args,ds):
    directory=args.out/ds
    directory.mkdir(exist_ok=False)
    vision.ensure(ds)
    start=time.monotonic()
    jobs=[(ds,seed,k,args.rounds) for seed in args.seeds for k in args.targets]
    if ds in vision.FILES:
        vision.pools(ds)
    logs=[]; finals=[]; alloc={}; cm=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(rows,end,sites,confusion) in enumerate(pool.map(train,jobs),1):
            logs.extend(rows);finals.append(end);cm.extend(confusion)
            for site in sites:
                key=(site['seed'],site['client'])
                md.verify(alloc.setdefault(key,site)==site,'Differing client assignments')
            if i%4==0 or i==len(jobs):
                print(ds,i,len(jobs),round(time.monotonic()-start,1),end['seed'],end['target'],round(end['accuracy_pct'],3),flush=True)
                pd.DataFrame(finals).to_csv(directory/'runs.csv',index=False,encoding='utf-8-sig')
                pd.DataFrame(logs).to_csv(directory/'rounds.csv',index=False,encoding='utf-8-sig')
                pd.DataFrame(alloc.values()).to_csv(directory/'sites.csv',index=False,encoding='utf-8-sig')
                if cm:pd.DataFrame(cm).to_csv(directory/'confusion.csv',index=False,encoding='utf-8-sig')
    vision.pools.cache_clear()
    (directory/'FINISHED.txt').write_text(f'{len(jobs)} runs; {len(logs)} rounds.\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets',nargs='+',choices=list(vision.FILES)+list(md.SETS),default=list(vision.FILES))
    ap.add_argument('--seeds',nargs='+',type=int,default=list(range(101,131)))
    ap.add_argument('--targets',nargs='+',type=int,choices=(4,5),default=[5,4])
    ap.add_argument('--rounds',type=int,default=50)
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--out',type=Path,default=RUNS/('dynamic_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    a=ap.parse_args()
    if min(a.seeds)<0 or min(a.workers,a.rounds)<1 or any(len(set(x))!=len(x) for x in (a.seeds,a.datasets,a.targets)):
        ap.error('Invalid settings or duplicate arguments')
    for ds in a.datasets: vision.ensure(ds)
    a.out.mkdir(parents=True,exist_ok=False)
    cfg=dict(vars(a),profiles_scale_limit=PROFILES,minimum=MINIMUM,clients=5,client_clipping=False,
          server_check=True,head_steps=3,head_lr=.15,encoder_lr=.1,source_commit=REV,
          scenario='clean',evaluation='new tasks: official test, medical tasks: official validation, pooled by assigned client',
          split='non_iid',alpha=.5,numpy=np.__version__,python=sys.version,local_precision_10_class='float32',
          aggregate_precision='int64 weighted numerator and float64 model update')
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2,default=str)+'\n')
    for ds in a.datasets:run_dataset(a,ds)

if __name__=='__main__':main()
