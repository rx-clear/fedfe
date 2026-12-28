"""Verify client-level confusion matrices and pair the six added methods with the frozen Dynamic5 runs."""
from pathlib import Path
from fedfe.analysis.workspace import analysis_dir
from fedfe.analysis.paper_tables import method_label
import numpy as np
import pandas as pd
import argparse,json
from scipy.stats import t
from fedfe.paths import RESULTS
NEW=['MNIST','Fashion-MNIST','CIFAR-10']
TASKS=NEW+['BreastMNIST','PneumoniaMNIST','VesselMNIST3D']
LEARNED=['FedAvg','FedProx','Local','FedRep','FloatHead','MatchedAvg']
ORDER=['Dynamic5','FedAvg','FedProx','FedRep','Local','FloatHead','MatchedAvg','Majority']
FIELDS=['accuracy_pct','macro_f1_pct','common_accuracy_pct','common_macro_f1_pct']
def check(cond,msg):
    if not cond:raise ValueError(msg)
def equal(a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
def scores(cm):
    # Supports a single matrix or a stack of per-client matrices.
    tp=np.diagonal(cm,axis1=-2,axis2=-1)
    den=cm.sum(axis=-1)+cm.sum(axis=-2)
    return np.stack((100*tp.sum(axis=-1)/cm.sum(axis=(-1,-2)),100*(2*tp/np.maximum(den,1)).mean(axis=-1)),axis=-1)
def majority(ds,seed,g):
    train=np.array([list(map(int,s.split())) for s in g.train_counts])
    val=np.array([list(map(int,s.split())) for s in g.eval_counts])
    yhat=train.argmax(1)
    mx=np.eye(train.shape[1],dtype=int)[yhat]
    cm=val[:,:,None]*mx[:,None,:]
    full=val.sum(0)[None,:,None]*mx[:,None,:]
    return dict(dataset=ds,seed=seed,method='Majority',rounds=0,**dict(zip(FIELDS,[*scores(cm.sum(0)),*scores(full).mean(0)])))
def communication(ds,m):
    p=3072 if ds=='CIFAR-10' else (28**3 if ds=='VesselMNIST3D' else 784)
    c=10 if ds in NEW else 1
    return {'Majority':0,'Local':0,'FedRep':(p+1)*16,'FloatHead':16*c,'Dynamic5':16*c}.get(m,(p+1)*16+17*c)
def pairs(out):
    stats=[]
    for ds,d in out.groupby('dataset',sort=False):
        for field in FIELDS:
            wide=d.pivot(index='seed',columns='method',values=field)
            for m in ORDER[1:]:
                z=wide.Dynamic5-wide[m]
                n=len(z)
                h=t.ppf(.975,n-1)*z.std()/np.sqrt(n) if n>1 else np.nan
                stats.append(dict(dataset=ds,metric=field,reference=m,n_pairs=n,dynamic5_minus_reference_pp=z.mean(),
                     ci95_low_pp=z.mean()-h,ci95_high_pp=z.mean()+h,positive=int((z>1e-9).sum()),
                     equal=int((abs(z)<=1e-9).sum()),negative=int((z< -1e-9).sum())))
    return pd.DataFrame(stats)
def inspect_ds(path,ds):
    p=path/ds
    check((p/'finished.txt').is_file(),ds+' incomplete')
    cfg=json.loads((p/'config.json').read_text())
    seeds=sorted(cfg['seeds'])
    check(cfg['dataset']==ds and cfg['rounds']==50 and cfg['methods']==LEARNED and
        cfg['mu']==.1 and cfg['joint_steps']==3 and cfg['clients']==5 and not cfg['clipping'] and
        cfg['alpha']==.5 and cfg['lr']==.1 and cfg['head_lr']==.15 and cfg['encoder_lr']==.1,'Config')
    nc=10 if ds in NEW else 2
    src=RESULTS/'dynamic'/ds
    frozen=pd.read_csv(src/'runs.csv').query('target==5 and seed in @seeds').copy()
    frozen['method']='Dynamic5'
    frozen['rounds']=frozen.completed_rounds
    check(sorted(frozen.seed)==seeds and frozen.rounds.eq(50).all() and frozen.rejected.eq(0).all(),'Reference')
    val=pd.read_csv(src/'sites.csv').query('seed in @seeds').sort_values(['seed','client'])
    maj=pd.DataFrame([majority(ds,k,g) for k,g in val.groupby('seed')])
    counts={k:np.asarray([list(map(int,v.split())) for v in g.eval_counts]) for k,g in val.groupby('seed')}
    end=pd.read_csv(p/'runs.csv')
    mats=pd.read_csv(p/'matrices.csv')
    hist=pd.read_csv(p/'curves.csv')
    names=LEARNED+([] if ds in NEW else ['Dynamic5'])
    keys=['seed','method']
    idx=pd.MultiIndex.from_product([seeds,sorted(names)],names=keys)
    check(all(f.dataset.eq(ds).all() for f in (end,mats,hist)) and end.rounds.eq(50).all(),'Task labels')
    check(end.set_index(keys).index.sort_values().equals(idx),'Missing run')
    check(mats.groupby(keys).size().index.equals(idx) and len(mats)==len(end)*5,'Matrix grid')
    hidx=pd.MultiIndex.from_product([seeds,sorted(LEARNED),[1,10,25,50]],names=keys+['round'])
    check(hist.set_index(keys+['round']).index.sort_values().equals(hidx) and hist.accuracy_pct.between(0,100).all(),'History')
    ref=end.set_index(keys)
    equal(hist[hist['round']==50].set_index(keys).accuracy_pct.sort_index(),end[end.method.isin(LEARNED)].set_index(keys).accuracy_pct.sort_index())
    for (seed,m),g in mats.groupby(keys):
        g=g.sort_values('client')
        check(g.client.tolist()==list(range(1,6)),'Client grid')
        def parse(tag):
            return np.array([list(map(int,v.split())) for v in g[tag]]).reshape(5,nc,nc)
        l=parse('assigned');c=parse('common')
        check((l>=0).all() and (c>=l).all() and (l.sum(2)==counts[seed]).all() and
               (c.sum(2)==counts[seed].sum(axis=0)).all(),'Confusion counts')
        if m in ('FedAvg','FedProx','MatchedAvg'):
            check((c==l.sum(0)).all(),'Inconsistent shared model')
        vals=[*scores(l.sum(0)),*scores(c).mean(0),min(scores(l)[:,0]),np.mean(scores(l)[:,0])]
        equal(ref.loc[(seed,m),FIELDS+['min_site_pct','mean_site_pct']].astype(float).values,vals)
    cols=['dataset','seed','method','rounds']+FIELDS
    if ds in NEW:
        tab=pd.concat([end[cols],frozen[cols],maj[cols]],ignore_index=True)
    else:
        for k in FIELDS[:2]:
            equal(end[end.method=='Dynamic5'].set_index('seed')[k].sort_index(),frozen.set_index('seed')[k].sort_index())
        tab=pd.concat([end[cols],maj[cols]],ignore_index=True)
    check(tab[FIELDS].apply(lambda x:x.between(0,100)).all().all() and len(tab)==len(seeds)*len(ORDER),'Scores')
    tab['eval_split']='test' if ds in NEW else 'validation'
    return tab,len(mats)*2
def report(path,tasks=TASKS):
    allrows=[];cm=0
    for ds in tasks:
        frame,n=inspect_ds(path,ds)
        allrows.append(frame);cm+=n
    runs=pd.concat(allrows,ignore_index=True)
    summary=[]
    for ds,g in runs.groupby('dataset',sort=False):
        for m in ORDER:
            v=g[g.method==m]
            row=dict(dataset=ds,eval_split=v.eval_split.iloc[0],method=m,n_seeds=len(v),rounds_per_seed=int(v.rounds.iloc[0]),
               upload_coordinates_per_client_round=communication(ds,m))
            for f in FIELDS:
                row[f]=v[f].mean()
                row[f.replace('_pct','_sd_pp')]=v[f].std()
            summary.append(row)
    table=pd.DataFrame(summary)
    for name,frame in [('summary',table),('runs',runs),('paired',pairs(runs))]:
        frame.to_csv(path/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.9f')
    status=dict(status='PASS',datasets=tasks,score_rows=len(runs),methods_per_dataset=len(ORDER),new_training_runs=int(runs.method.isin(LEARNED).sum()),
      additional_medical_dynamic5_replays=int(((~runs.dataset.isin(NEW))&(runs.method=='Dynamic5')).sum()),client_confusion_matrices_checked=cm,
      comparison_pairs=len(runs)-len(runs[runs.method=='Dynamic5']))
    (path/'audit.json').write_text(json.dumps(status,indent=2)+'\n')
    for metric in ('accuracy_pct', 'common_accuracy_pct'):
        view = table.pivot(index='dataset', columns='method', values=metric)[ORDER]
        print(view.rename(columns=method_label).round(3).to_string())
    print(status)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path,nargs='?',default=RESULTS/'baselines')
    ap.add_argument('--datasets',choices=TASKS,nargs='+',default=TASKS)
    a=ap.parse_args()
    with analysis_dir(a.directory, "baselines") as working:
        report(working,a.datasets)

if __name__ == "__main__":
    main()
