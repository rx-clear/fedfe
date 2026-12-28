"""Offline audit, strict-quorum results and independent outage budgets."""
from pathlib import Path
from fedfe.analysis.workspace import analysis_dir
from fedfe.analysis.paper_tables import method_label
import argparse,json,math
import numpy as np
import pandas as pd
from scipy.stats import nbinom,binom,t
from fedfe.range_check.policy import PROFILES
from fedfe.analysis.analysis_compare import TASKS,NEW,scores,check,equal
from fedfe.paths import RESULTS
METHODS=['Dynamic5','FedAvg','FedProx','FedRep']
FIELDS=['accuracy_pct','macro_f1_pct','common_accuracy_pct','common_macro_f1_pct']
INDEX=['seed','drop_pct','method']
def masks(seeds,n,p):
    return np.stack([np.random.Generator(np.random.PCG64([20261225,int(i),447])).uniform(size=(n,5))>=p/100 for i in seeds])
def probability(p,k):
    return sum(math.comb(5,c)*(1-p)**c*p**(5-c) for c in range(k,6))
def schedule(seeds,n,rates):
    rows=[]
    for r in rates:
        p=r/100
        sample=masks(seeds,n,r)
        counts=sample.sum(axis=-1)
        for k in [1,2,3,4,5]:
            q=probability(p,k)
            expected=n/q if q>0 else np.inf
            cap=int(n+nbinom.ppf(.95,n,q)) if q>0 else np.inf
            if q>0:
                check(binom.sf(n-1,cap,q)>=.95-1e-13 and binom.sf(n-1,cap-1,q)<.95,'Minimum budget')
            successful=(counts>=k).sum(1)
            rows.append(dict(drop_pct=r,minimum=k,clients=5,seed_count=len(seeds),attempts=n,success_pct=100*q,
                expected_commits=n*q,mean_observed_commits=successful.mean(),min_observed_commits=successful.min(),
                max_observed_commits=successful.max(),observed_dropout_pct=100*(1-sample.mean()),
                observed_success_pct=100*successful.mean()/n,all_success_probability=q**n,
                observed_perfect_runs=int(np.sum(successful==n)),mean_attempts_to_target=expected,
                minimum_attempts_for_95pct=cap,within_100_probability=binom.sf(n-1,100,q),
                max_simultaneous_offline=5-k))
    return pd.DataFrame(rows)
def write(df,path):
    df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g')
def review(folder,ds):
    p=folder/ds
    check((p/'finished.txt').exists(),ds+' unfinished')
    cfg=json.loads((p/'config.json').read_text())
    seeds=sorted(cfg['seeds']);rates=sorted(cfg['rates']);n=cfg['attempts']
    check(cfg['dataset']==ds and cfg['clients']==5 and cfg['quorum']==4 and
        set(cfg['methods'])==set(METHODS) and cfg['no_clipping'] and 0 in rates,'Config')
    r=pd.read_csv(p/'rounds.csv',dtype={'online':str})
    curves=pd.read_csv(p/'runs.csv')
    cm=pd.read_csv(p/'matrices.csv')
    check(all(z.dataset.eq(ds).all() for z in (r,curves,cm)),'Dataset mismatch')
    ref=pd.read_csv(RESULTS/'dynamic'/ds/'sites.csv').set_index(['seed','client'])
    expected=pd.MultiIndex.from_product([seeds,rates,sorted(METHODS)],names=INDEX)
    end=curves.set_index(INDEX).sort_index()
    check(end.index.equals(expected) and curves.attempts.eq(n).all() and
          curves.eval_split.eq('test' if ds in NEW else 'validation').all(),'Run grid')
    grid=pd.MultiIndex.from_product([seeds,rates,range(1,n+1)],names=['seed','drop_pct','attempt'])
    check(r.set_index(['seed','drop_pct','attempt']).index.sort_values().equals(grid),'Round grid')
    check(cm.groupby(INDEX).size().index.equals(expected) and cm.groupby(INDEX).size().eq(5).all(),'Matrix grid')
    labels={}
    for seed in seeds:
        sites=ref.loc[seed].sort_index()
        labels[seed]=np.asarray([list(map(int,v.split())) for v in sites.eval_counts])
    for rate in rates:
        test=masks(seeds,n,rate)
        for i,seed in enumerate(seeds):
            z=r[(r.seed==seed)&(r.drop_pct==rate)].sort_values('attempt')
            actual=np.asarray([list(map(int,s)) for s in z.online])
            check(np.array_equal(actual,test[i]),'Wrong availability')
            ct=actual.sum(axis=1)
            good=ct>=4
            mass=actual@ref.loc[seed].sort_index().n_train.to_numpy()
            check(np.array_equal(ct,z.n_online) and np.array_equal(good,z.commit) and
                np.array_equal(mass*good,z.committed_mass),'Quorum or weight')
            check(z.range_rejections.eq(0).all() and ((z.dynamic_profile>0)==good).all() and z.max_abs_q.ge(0).all(),'Range')
            for j,peak in zip(z.dynamic_profile,z.max_abs_q):
                check((j==0 and peak==0) or (1<=j<=6 and peak<=PROFILES[j-1][1]),'Bad integer update')
            last=end.loc[(seed,rate)]
            check(last.commits.eq(good.sum()).all() and last.missed_links.eq(5*n-ct.sum()).all(),'Completion mismatch')
    k=10 if ds in NEW else 2
    for (seed,rate,m),g in cm.groupby(INDEX):
        g=g.sort_values('client')
        check(g.client.tolist()==[1,2,3,4,5],'Client IDs')
        a,b=[np.asarray([list(map(int,v.split())) for v in g[c]]).reshape(5,k,k) for c in ['assigned','common']]
        check((a>=0).all() and (b>=a).all() and np.array_equal(a.sum(2),labels[seed]) and
              (b.sum(2)==labels[seed].sum(0)).all(),'Evaluation populations')
        if m in ['FedAvg','FedProx']:check((b==a.sum(0)).all(),'Global model should give identical results')
        v=[*scores(a.sum(0)),*scores(b).mean(0),np.min(scores(a)[:,0]),np.mean(scores(a)[:,0])]
        equal(end.loc[(seed,rate,m),FIELDS+['min_site_pct','mean_site_pct']].astype(float).values,v)
    old=pd.read_csv(RESULTS/'baselines'/'runs.csv')
    old=old[old.dataset==ds].set_index(['seed','method'])
    ref0=end.xs(0,level='drop_pct')[FIELDS]
    diff=(ref0-old.loc[ref0.index,FIELDS]).abs() if n==50 else None
    return curves,cfg,diff,2*len(cm)
def calc(runs):
    comparison=[];summ=[]
    for ds,f in runs.groupby('dataset',sort=False):
        for p,x in f.groupby('drop_pct'):
            target=x[x.method=='Dynamic5'].set_index('seed')
            for m in METHODS:
                g=x[x.method==m].set_index('seed')
                base=f[(f.method==m)&(f.drop_pct==0)].set_index('seed')
                row=dict(dataset=ds,eval_split=g.eval_split.iloc[0],drop_pct=p,method=m,n_seeds=len(g),attempts=int(g.attempts.iloc[0]),
                         mean_commits=g.commits.mean(),mean_skips=g.attempts.mean()-g.commits.mean(),
                         observed_drop_pct=100*g.missed_links.sum()/(5*g.attempts.sum()))
                for col in FIELDS:
                    row[col]=g[col].mean()
                    row[col.replace('_pct','_sd_pp')]=g[col].std()
                    row[col.replace('_pct','_vs_zero_pp')]=(g[col]-base[col]).mean()
                    for endpoint,z in [('method_minus_zero',g[col]-base[col]),('dynamic5_minus_method',target[col]-g[col]),
                       ('dynamic5_change_minus_method_change',(target[col]-f[(f.method=='Dynamic5')&(f.drop_pct==0)].set_index('seed')[col])-(g[col]-base[col]))]:
                        if endpoint!='method_minus_zero' and m=='Dynamic5':continue
                        count=len(z)
                        half=t.ppf(.975,count-1)*z.std()/math.sqrt(count) if count>1 else np.nan
                        comparison.append(dict(dataset=ds,drop_pct=p,metric=col,method=m,contrast=endpoint,n_pairs=count,
                            mean_pp=z.mean(),ci95_low_pp=z.mean()-half,ci95_high_pp=z.mean()+half))
                row['min_site_accuracy_pct']=g.min_site_pct.mean()
                summ.append(row)
    return pd.DataFrame(summ),pd.DataFrame(comparison)
def audit(root,tasks):
    allruns=[];diffs=[];total=0;config=None
    for ds in tasks:
        a,c,d,k=review(root,ds)
        allruns.append(a);total+=k
        if d is not None:diffs.append(d.reset_index().assign(dataset=ds))
        cfg=(c['seeds'],c['attempts'],c['rates'])
        if config is None:config=cfg
        check(cfg==config,'Unpaired tasks')
    runs=pd.concat(allruns,ignore_index=True)
    plan=schedule(*config)
    summary,paired=calc(runs)
    for name,data in [('summary',summary),('schedule',plan),('paired',paired),('runs',runs)]:
        write(data,root/(name+'.csv'))
    if diffs:
        delta=pd.concat(diffs,ignore_index=True)
        write(delta,root/'zero_vs_previous_abs_pp.csv')
    else:delta=None
    counts=dict(status='PASS',datasets=tasks,training_runs=len(runs),round_opportunities_by_method=int(runs.attempts.sum()),
        committed_model_updates=int(runs.commits.sum()),client_confusion_matrices_verified=total,seed_rate_pairs=len(config[0])*len(config[2]),
        clean_reference_max_absolute_pp=float(delta[FIELDS].max().max()) if delta is not None else None)
    (root/'audit.json').write_text(json.dumps(counts,indent=2)+'\n')
    view = summary.pivot(index=['dataset', 'method'], columns='drop_pct', values='accuracy_pct')
    print(view.rename(index=method_label, level='method').round(3).to_string(), flush=True)
    print(counts,flush=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path,nargs='?',default=RESULTS/'dropout')
    ap.add_argument('--datasets',nargs='+',choices=TASKS,default=TASKS)
    a=ap.parse_args()
    with analysis_dir(a.directory, "dropout") as working:
        audit(working,a.datasets)

if __name__ == "__main__":
    main()
