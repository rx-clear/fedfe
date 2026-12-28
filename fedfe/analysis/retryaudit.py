"""Verify both endpoints on paired FedFE trajectories with 20% link unavailability."""
import argparse, json
from pathlib import Path
from fedfe.analysis.workspace import analysis_dir
from fedfe.analysis.paper_tables import FEDFE_LABEL
import numpy as np
import pandas as pd
from scipy.stats import t
from fedfe.paths import RESULTS
from fedfe.range_check.policy import PROFILES
from fedfe.analysis.dropaudit import FIELDS, masks, write
from fedfe.analysis.analysis_compare import NEW, check, equal, scores
def retry_audit(retries,main):
    check((retries/'finished.txt').is_file(),'Incomplete retry run')
    cfg=json.loads((retries/'config.json').read_text())
    check(cfg['rate']==20 and cfg['quorum']==4 and cfg['target']==50,'Retry settings')
    data=pd.read_csv(retries/'runs.csv')
    trace=pd.read_csv(retries/'rounds.csv',dtype={'online':str})
    matrix=pd.read_csv(retries/'matrices.csv')
    key=['dataset','seed','endpoint']
    ix=pd.MultiIndex.from_product([sorted(cfg['datasets']),sorted(cfg['seeds']),['attempt50','commit50']],names=key)
    rows=data.set_index(key).sort_index()
    check(rows.index.equals(ix) and matrix.groupby(key).size().index.equals(ix) and
          len(matrix)==len(rows)*5 and not matrix.duplicated(key+['client']).any(),'Endpoint grid')
    check(all(z.drop_pct.eq(20).all() and z.method.eq('Dynamic5').all() for z in [data,trace,matrix]),'Method or rate')
    check(trace.groupby(key[:2]).size().index.equals(ix.droplevel(2).unique()),'Trace grid')
    matched=pd.read_csv(main/'runs.csv')
    ref=matched[(matched.drop_pct==20)&(matched.method=='Dynamic5')].set_index(key[:2])
    rates=[];metrics=[]
    for ds in cfg['datasets']:
        nc=10 if ds in NEW else 2
        sites=pd.read_csv(RESULTS/'dynamic'/ds/'sites.csv').set_index(['seed','client'])
        for seed in cfg['seeds']:
            z=trace[(trace.dataset==ds)&(trace.seed==seed)].sort_values('attempt')
            check(np.array_equal(z.attempt,np.arange(1,len(z)+1)),'Trace order')
            online=masks([seed],len(z),20)[0]
            check(np.array_equal(online,[[int(v) for v in s] for s in z.online]),'Availability mismatch')
            ok=online.sum(1)>=4
            check(np.array_equal(z.commits,np.cumsum(ok)) and ok.sum()==50 and ok[-1] and np.array_equal(z.profile>0,ok),'Retry stopping time')
            for j,m in zip(z.profile,z.peak):
                check((j==0 and m==0) or (1<=j<=6 and 0<=m<=PROFILES[j-1][1]),'Range')
            y=np.array([list(map(int,s.split())) for s in sites.loc[seed].sort_index().eval_counts])
            for which,n in [('attempt50',50),('commit50',len(z))]:
                r=rows.loc[(ds,seed,which)]
                check(r.attempts==n and r.commits==ok[:n].sum(),'Wrong endpoint')
                g=matrix[(matrix.dataset==ds)&(matrix.seed==seed)&(matrix.endpoint==which)].sort_values('client')
                check(g.client.to_list()==[1,2,3,4,5],'Missing site')
                a,b=[np.asarray([list(map(int,v.split())) for v in g[c]]).reshape(5,nc,nc) for c in ['assigned','common']]
                check((a>=0).all() and (b>=a).all() and np.array_equal(a.sum(2),y) and (b.sum(2)==y.sum(0)).all(),'Evaluation counts')
                equal(r[FIELDS].astype(float).values,[*scores(a.sum(0)),*scores(b).mean(0)])
        a=rows.loc[ds].xs('attempt50',level='endpoint')
        b=rows.loc[ds].xs('commit50',level='endpoint')
        original=ref.loc[ds].loc[a.index]
        equal(a.commits,original.commits)
        for col in FIELDS:
            delta=b[col]-a[col]
            half=t.ppf(.975,len(a)-1)*delta.std()/np.sqrt(len(a)) if len(a)>1 else np.nan
            metrics.append(dict(dataset=ds,metric=col,n_pairs=len(a),first50_mean_commits=a.commits.mean(),
                    attempts_to_50_mean=b.attempts.mean(),attempts_min=b.attempts.min(),attempts_max=b.attempts.max(),
                    at_50_attempts_pct=a[col].mean(),at_50_commits_pct=b[col].mean(),
                    paired_gain_pp=delta.mean(),ci95_low_pp=delta.mean()-half,ci95_high_pp=delta.mean()+half,
                    replay_vs_main_max_abs_pp=(a[col]-original[col]).abs().max()))
    table=pd.DataFrame(metrics)
    write(table,retries/'summary.csv')
    summary=dict(status='PASS',max_replay_delta_pp=table.replay_vs_main_max_abs_pp.max(),
                 retry_trajectories=len(rows)//2,client_confusion_matrices_verified=2*len(matrix))
    (retries/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(FEDFE_LABEL)
    print(table[table.metric=='accuracy_pct'].round(4).to_string(index=False))
    print(summary)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('retries',type=Path,nargs='?',default=RESULTS/'retry')
    ap.add_argument('--main',type=Path,default=RESULTS/'dropout')
    a=ap.parse_args()
    with analysis_dir(a.retries, "retry") as working:
        retry_audit(working,a.main)

if __name__ == "__main__":
    main()
