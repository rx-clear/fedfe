"""Offline verification and summary for the six-dataset package."""
from pathlib import Path
from fedfe.analysis.workspace import analysis_dir
from fedfe.analysis.paper_tables import method_label
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import t
from fedfe.analysis.audit_base import ARCHIVED_PROFILES, check, profiles_for_config, test_policy
from fedfe.paths import RESULTS, CONFIGS
NEW=['MNIST','Fashion-MNIST','CIFAR-10']
KEY=['dataset','seed','target']
SCORES=['accuracy_pct','macro_f1_pct','common_accuracy_pct','common_macro_f1_pct']

def close(a,b,msg):
    check(np.allclose(a,b,atol=1e-10,rtol=0,equal_nan=True),msg)

def info(code):
    return json.loads((CONFIGS/'sources.json').read_text())[code]

def validate_dataset(directory,ds,cfg,profiles):
    path=directory/ds
    check((path/'FINISHED.txt').is_file(),f'Incomplete {ds}')
    r=pd.read_csv(path/'rounds.csv',keep_default_na=False)
    f=pd.read_csv(path/'runs.csv')
    sites=pd.read_csv(path/'sites.csv')
    seeds,targets,rounds=cfg['seeds'],cfg['targets'],cfg['rounds']
    expected=pd.MultiIndex.from_product([[ds],seeds,targets],names=KEY)
    check(f.set_index(KEY).index.sort_values().equals(expected.sort_values()),'Runs grid')
    check(r.groupby(KEY).size().index.equals(expected.sort_values()) and (r.groupby(KEY).size()==rounds).all()
          and not r.duplicated(KEY+['round']).any() and r['round'].between(1,rounds).all(),'Round grid')
    check((r.n_included>=r.target).all() and (r.n_included+r.rejected==5).all()
          and (r.number_at_previous_profile<r.target).all(),'Quorum and previous profile')
    check((r.max_abs_accepted<=r.limit).all() and r.max_abs_q.gt(r.limit).equals(r.rejected.gt(0))
          and r.limit.le(31).all() and r.mean_abs_rounding_error.between(0,.5/r.scale+1e-13).all(),'Bounds')
    check(all(1<=j<=len(profiles) and profiles[j-1]==(s,b) for j,s,b in zip(r.profile,r.scale,r.limit)),'Profile mismatch')
    close(r.decoded_limit,r.limit/r.scale,'Decoding')
    check(f.completed_rounds.eq(rounds).all() and f.submissions.eq(5*rounds).all() and
          f.set_index(KEY).rejected.sort_index().equals(r.groupby(KEY).rejected.sum()),'Totals')
    nclass=10 if ds in NEW else 2
    mode='test' if ds in NEW else 'validation'
    meta=info(ds)
    ntr,nte=meta['train'],meta[mode]
    check(f.eval_split.eq(mode).all() and f.n_train.eq(ntr).all() and f.n_eval.eq(nte).all()
         and f.classes.eq(nclass).all() and f.head_size.eq(160 if ds in NEW else 16).all(),'Task metadata')
    check(sites.dataset.eq(ds).all() and len(sites)==5*len(seeds) and sites.n_train.min()>=25
          and sites.n_eval.min()>0 and not sites.duplicated(['seed','client']).any(),'Site counts')
    weights=sites.set_index(['seed','client']).n_train.to_dict()
    class_counts={}
    for seed,g in sites.groupby('seed'):
        check(set(g.client)==set(range(1,6)) and g.n_train.sum()==ntr and g.n_eval.sum()==nte,'Class allocation')
        for prefix in ['train','eval']:
            counts=np.array([list(map(int,v.split())) for v in g[prefix+'_counts']])
            check(counts.shape==(5,nclass) and counts.min()>=0 and
                  np.array_equal(counts.sum(axis=1),g['n_'+prefix].values),'Label counts')
            check(np.array_equal(class_counts.setdefault(prefix,counts.sum(axis=0)),counts.sum(axis=0)),'Class totals changed')
    for a in r.itertuples():
        ids=set(map(int,str(a.included_ids).split()))
        check(len(ids)==a.n_included and a.training_count==ntr and
              sum(weights[a.seed,i] for i in ids)==a.accepted_train_count,'Mass or participant mismatch')
    for m in SCORES:
        if m.startswith('common') and ds not in NEW:check(f[m].isna().all(),'Medical common metric')
        else:check(f[m].between(0,100).all(),'Metric bounds')
    if ds in NEW:
        cf=pd.read_csv(path/'confusion.csv')
        check(len(cf)==10*len(f) and cf.dataset.eq(ds).all() and
              cf.groupby(KEY).size().index.equals(expected.sort_values()),'Confusion grid')
        indexed=f.set_index(KEY)
        for group,g in cf.groupby(KEY):
            check(sorted(g.true_label)==list(range(10)),'Labels')
            m=g.sort_values('true_label')[['pred_'+str(i) for i in range(10)]].values
            check(m.min()>=0 and np.array_equal(m.sum(1),class_counts['eval']) and m.sum()==10000,'Test cases')
            close(np.trace(m)/m.sum()*100,indexed.loc[group,'accuracy_pct'],'Confusion accuracy')
            close(np.mean(2*m.diagonal()/(m.sum(1)+m.sum(0)))*100,indexed.loc[group,'macro_f1_pct'],'Confusion F1')
    elif rounds==50 and set(seeds).issubset(range(101,131)):
        old=pd.read_csv(RESULTS/'reference/prior_medical_dynamic.csv').set_index(KEY)
        # Replacing the old 8/16 caps can change the participants for target 4.
        # Clean target 5 retains the same scales and accepts all five clients.
        new=(f if profiles == ARCHIVED_PROFILES else f[f.target==5]).set_index(KEY)
        for m in ['accuracy_pct','macro_f1_pct']:
            close(new[m],old.loc[new.index,'val_'+m],'Prior medical score')
        check(new.rejected.equals(old.loc[new.index,'rejected']),'Prior medical rejection count')
    return f,r

def fixed_reference(root,ds,cfg):
    if ds not in NEW:
        if cfg['rounds']!=50 or not set(cfg['seeds']).issubset(range(101,131)):return pd.DataFrame()
        b=pd.concat([pd.read_csv(RESULTS/'reference'/f'fixed{scale}.csv') for scale in (64,512)],ignore_index=True)
        b=b[(b.dataset==ds)&(b.seed.isin(cfg['seeds']))].copy()
        b=b.rename(columns={'val_accuracy_pct':'accuracy_pct','val_macro_f1_pct':'macro_f1_pct'})
        b['eval_split']='validation'
        b['common_accuracy_pct']=np.nan;b['common_macro_f1_pct']=np.nan
        return b
    if root is None or not (root/ds).exists(): return pd.DataFrame()
    p=root/ds
    check((p/'FINISHED.txt').is_file(),f'Incomplete baseline {ds}')
    r=pd.read_csv(p/'rounds.csv',keep_default_na=False);b=pd.read_csv(p/'runs.csv')
    conf=json.loads((p/'config.json').read_text())
    check(conf['rounds']==cfg['rounds'] and conf['dataset']==ds and not conf['client_clipping']
          and conf['server_check'] and conf['limit']==31 and conf['minimum']==4,'Baseline config')
    check(set(cfg['seeds']).issubset(conf['seeds']) and b.dataset.eq(ds).all() and r.dataset.eq(ds).all()
          and b.limit.eq(31).all() and r.limit.eq(31).all() and b.submitted.eq(b.attempts*5).all(),'Fixed settings')
    keys=['scale','seed']
    idx=pd.MultiIndex.from_product([[64,512],conf['seeds']],names=keys)
    end=b.set_index(keys).sort_index()
    check(end.index.equals(idx.sort_values()) and not r.duplicated(keys+['round']).any(),'Fixed grid')
    check(end.rejected.equals(r.groupby(keys).rejected.sum()) and end.completed_rounds.equals(r.groupby(keys).committed.sum())
         and end.attempts.equals(r.groupby(keys).size()) and end.attempts.equals(r.groupby(keys)['round'].max()),'Fixed totals')
    check(r.committed.eq(r.rejected<=1).all() and r.max_abs_q.gt(31).equals(r.rejected.gt(0))
          and r.aggregate_weight.eq(0).equals(r.committed.eq(0)),'Fixed checks')
    done=end.status.eq('completed')
    check(done.equals(end.completed_rounds.eq(cfg['rounds'])) and done.equals(end[SCORES].notna().all(axis=1))
          and end.loc[~done,SCORES].isna().all().all() and (end.attempts-end.completed_rounds).eq(~done).all(),'Fixed scoring')
    return b[b.seed.isin(cfg['seeds'])].copy()

def group_summary(ds,method,frame,active=True):
    valid=frame.accuracy_pct.notna()
    submissions=int(frame['submissions' if active else 'submitted'].sum())
    row=dict(dataset=ds,eval_split=frame.eval_split.iloc[0],method=method,runs=len(frame),
             completed=int(valid.sum()),stopped=int((~valid).sum()),submissions=submissions,
             rejected=int(frame.rejected.sum()),accepted_pct=100*(1-frame.rejected.sum()/submissions))
    for k in SCORES:
        row[k]=frame[k].mean()
        row[k.replace('_pct','_sd_pp')]=frame[k].std()
    return row

def audit(directory,fixed=None):
    cfg=json.loads((directory/'config.json').read_text())
    profiles=profiles_for_config(cfg)
    combinations=test_policy(profiles)
    check(cfg['minimum']==4 and
          cfg['server_check'] and not cfg['client_clipping'] and cfg['scenario']=='clean','Config')
    rot=[];traces=[];paired=[];summary=[]
    for ds in cfg['datasets']:
        f,r=validate_dataset(directory,ds,cfg,profiles)
        rot.append(f);traces.append(r)
        groups={}
        for j in sorted(cfg['targets'],reverse=True):
            g=f[f.target==j]
            name='dynamic'+str(j)
            groups[name]=g.set_index('seed')
            summary.append(group_summary(ds,name,g))
        baselines=fixed_reference(fixed,ds,cfg)
        if not baselines.empty:
            for s,b in baselines.groupby('scale'):
                name='fixed'+str(s)
                summary.append(group_summary(ds,name,b,False))
                groups[name]=b.set_index('seed')
        if 'dynamic5' not in groups:continue
        for name,b in groups.items():
            if name=='dynamic5':continue
            for m in SCORES:
                if ds not in NEW and m.startswith('common'):continue
                z=(groups['dynamic5'][m]-b[m]).dropna()
                ci=t.ppf(.975,len(z)-1)*z.std(ddof=1)/np.sqrt(len(z)) if len(z)>1 else np.nan
                paired.append(dict(dataset=ds,metric=m,reference=name,n_pairs=len(z),dynamic5_minus_reference_pp=z.mean(),
                                  ci95_low_pp=z.mean()-ci,ci95_high_pp=z.mean()+ci))
    f=pd.concat(rot,ignore_index=True)
    r=pd.concat(traces,ignore_index=True)
    profile_counts=r.groupby(['dataset','target','profile','scale','limit']).size().reset_index(name='rounds')
    table=pd.DataFrame(summary)
    for name,d in [('summary',table),('paired',pd.DataFrame(paired)),('profiles',profile_counts)]:
        d.to_csv(directory/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.9f')
    v=table[table.dataset.isin(NEW)]
    report=dict(status='PASS',policy_combinations_tested=combinations,dynamic_runs=len(f),dynamic_rounds=len(r),
                dynamic_new_runs=len(f[f.dataset.isin(NEW)]),dynamic_medical_runs=len(f[~f.dataset.isin(NEW)]),
                new_fixed_runs=int(v.loc[v.method.str.startswith('fixed'),'runs'].sum()),
                new_confusion_matrices_checked=len(f[f.dataset.isin(NEW)]))
    (directory/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    view = table.assign(method=table.method.map(method_label))
    print(view[['dataset','method','completed','accepted_pct','accuracy_pct','macro_f1_pct','common_accuracy_pct']].round(3).to_string(index=False))
    print(report)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',nargs='?',type=Path,default=RESULTS / "dynamic")
    p.add_argument('--fixed',type=Path)
    a=p.parse_args()
    root=a.fixed if a.fixed else ((RESULTS/'fixed') if a.directory.resolve() == RESULTS / "dynamic" else None)
    with analysis_dir(a.directory, "dynamic") as working:
        audit(working,root)

if __name__ == "__main__":
    main()
