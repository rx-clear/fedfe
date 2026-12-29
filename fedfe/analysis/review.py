"""Check the scale review logs. Optional replay rebuilds the model using raw public data."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from fedfe.analysis.audit_base import check
from fedfe.analysis.workspace import analysis_dir
from fedfe.datasets.meddata import SETS
from fedfe.paths import RUNS

SCALES = (512,256,128,64)
ALL = (1,2,3,4,5)
FOUR = ALL[:4]
CASES = ('original','reviewed','clean')
METRICS = ('accuracy_4_pct','macro_f1_4_pct')


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def ints(s):
    return tuple(map(int,s.split()))


def config(root):
    check((root/'FINISHED.txt').exists(), f'Incomplete experiment {root}')
    cfg = json.loads((root/'config.json').read_text(encoding='utf-8'))
    check(cfg['policy']=='review-v1' and cfg['direction_verification'] is False, 'Policy')
    return cfg


def validate_round(r):
    affected = int(r['step'])>1 and r['case']!='clean'
    reviewed = affected and r['case']=='reviewed'
    reports = ints(r['reports'])
    weights = ints(r['weights'])
    ids = FOUR if affected else ALL
    check(len(reports)==5 and min(reports)>=1 and max(reports)<=4, 'Invalid reports')
    check(len(weights)==5 and min(weights)>=25 and sum(weights)==SETS[r['dataset']][0][0], 'Weights')
    start = SCALES[max(reports)-1]
    oracle = SCALES[max(reports[:len(ids)])-1]
    final = oracle if reviewed else start
    retry = int(start!=final)
    check((int(r['provisional']),int(r['final']),int(r['oracle']))==(start,final,oracle), 'Scale choice')
    check(int(r['redone'])==retry and int(r['extra_uploads'])==4*retry,'Unexpected retry')
    check(ints(r['included'])==ids and int(r['mass'])==sum(weights[:len(ids)]), 'Client set or weight')
    z, ref = ints(r['numerator']), ints(r['reference'])
    check(len(z)==len(ref)==16 and max(map(abs,z+ref))<=31*int(r['mass']), 'Numerator bounds')
    if final==oracle:
        check(z==ref, 'Incorrect weighted sum')
    before,after = (float(r[k]) for k in ('mae_provisional','mae_final'))
    check(0<=after<=before+1e-14 and before<=.5/start+1e-14 and after<=.5/final+1e-14
          and (retry or before==after), 'Rounding errors')
    alts = tuple(min(s,oracle) for s in SCALES) if reviewed else ()
    check(ints(r['counterfactual_scales'])==alts and
          ints(r['counterfactual_redone'])==tuple(int(s!=oracle) for s in alts),'Counterfactuals')


def independent(ds,seed,trace,end):
    """No fifth client, report or supplied scale after the first normal step."""
    from fedfe.core.backend import init, model
    sites,head,state,w = init(ds,'non_iid',seed)
    for step in range(1,len(trace)+1):
        n = 5 if step==1 else 4
        d,state = model.local_updates(sites[:n],head,state[:n])
        for scale in SCALES:
            vals = [[round(float(x)*scale) for x in client] for client in d]
            if all(-31<=x<=31 for row in vals for x in row):
                break
        else:
            raise ValueError('No feasible reference scale')
        z = tuple(sum(int(w[i])*vals[i][j] for i in range(n)) for j in range(head.size))
        mass = int(w[:n].sum())
        r = trace[step]
        check(ints(r['weights'])==tuple(w) and int(r['final'])==scale and int(r['mass'])==mass
              and ints(r['numerator'])==z,'Independent model step mismatch')
        head = head+(np.array(z)/(mass*scale)).reshape(head.shape)
    score = model.evaluate(sites[:4],head,state)
    check(all(abs(float(end[k+'_4_pct'])-100*score[k])<=1e-10 for k in ('accuracy','macro_f1')),
          'Independent validation score mismatch')


def dataset(ds,cfg,root,previous,replay,linked):
    seeds,steps = cfg['seeds'],cfg['rounds']
    frames = {(s,c):{} for s,c in product(seeds,CASES)}
    for r in read(root/ds/'rounds.csv'):
        key = int(r['seed']),r['case']
        step = int(r['step'])
        check(r['dataset']==ds and key in frames and 1<=step<=steps and step not in frames[key], 'Round grid')
        validate_round(r)
        frames[key][step] = r
    check(all(len(v)==steps for v in frames.values()),'Missing step')
    scores = pd.read_csv(root/ds/'runs.csv').set_index(['seed','case'],verify_integrity=True)
    check(set(scores.index)==set(frames) and scores.dataset.eq(ds).all()
          and all(scores[m].between(0,100).all() for m in METRICS),'Score grid')
    if previous:
        prior = {(int(r['seed']),r['case'],int(r['step'])):r for r in read(previous/ds/'rounds.csv')
                 if r['case'] in ('clean','overflow_1')}
        end = pd.read_csv(previous/ds/'runs.csv').set_index(['seed','case'],verify_integrity=True)
    for seed in seeds:
        reference = frames[seed,'clean'][1]
        for case in CASES:
            series = frames[seed,case]
            check(all(r['weights']==reference['weights'] for r in series.values()), 'Site allocation')
            check(all(series[1][k]==reference[k] for k in ('provisional','numerator','reference')), 'Warm-up')
            if previous and case!='reviewed':
                name = 'clean' if case=='clean' else 'overflow_1'
                for step,r in series.items():
                    old = prior[seed,name,step]
                    check((r['final'],r['numerator'],r['mass'])==
                          (old['scale'],old['numerator'],old['committed_weight']), 'Old trajectory changed')
                check(all(abs(scores.loc[(seed,case),m]-end.loc[(seed,name),m])<1e-10 for m in METRICS),
                      'Old score mismatch')
        a,b = (frames[seed,c][2] for c in ('original','reviewed'))
        check(all(a[k]==b[k] for k in ('reports','oracle','reference','provisional')), 'Step-2 inputs')
        linked[ds,seed] = b
        if replay:
            independent(ds,seed,frames[seed,'reviewed'],scores.loc[seed,'reviewed'])
    orig = [frames[s,'original'][j] for s,j in product(seeds,range(2,steps+1))]
    new = [frames[s,'reviewed'][j] for s,j in product(seeds,range(2,steps+1))]
    n = len(new)
    retries = sum(int(r['redone']) for r in new)
    result = dict(dataset=ds,seeds=len(seeds),affected_rounds=n,
                  original_scale_differences=sum(r['final']!=r['oracle'] for r in orig),
                  new_scale_differences=sum(r['final']!=r['oracle'] for r in new),
                  reencoded_rounds=retries,reencoded_pct=100*retries/n,extra_uploads=4*retries,
                  extra_upload_pct=100*4*retries/(n*5),matched_coordinates=16*n,alternate_reports=4*n,
                  coarse_report_retries=sum(ints(r['counterfactual_redone'])[-1] for r in new),
                  mean_abs_error_before=np.mean([float(r['mae_provisional']) for r in new]),
                  mean_abs_error_after=np.mean([float(r['mae_final']) for r in new]))
    pairs = []
    for m in METRICS:
        a,b = (scores.xs(c,level='case')[m].sort_index() for c in ('original','reviewed'))
        change = b-a
        half = t.ppf(.975,len(seeds)-1)*change.std()/np.sqrt(len(seeds)) if len(seeds)>1 else np.nan
        pairs.append(dict(dataset=ds,metric=m,n=len(seeds),old_pct=a.mean(),new_pct=b.mean(),
                          delta_pp=change.mean(),low95_pp=change.mean()-half,high95_pp=change.mean()+half))
    return result,pairs


def secure(root,linked):
    from experiments.review_crypto import FIXTURES
    cfg = config(root)
    names = cfg['fixtures']
    check(names and set(names)<=set(FIXTURES) and len(set(names))==len(names)
          and cfg['plaintext_warmup']==1 and cfg['encrypted_model_step']==2,'Secure fixtures')
    records = read(root/'attempts.csv')
    coords = read(root/'coordinates.csv') if (root/'coordinates.csv').exists() else []
    check(set(r['fixture'] for r in records)==set(names),'Secure sessions')
    expected, sessions, digests, evidence = {},set(),set(),set()
    proof_unit,share_unit = set(),set()
    for name in names:
        ds,seed,fail = FIXTURES[name]
        check((ds,seed) in linked, 'Include corresponding training dataset and seed')
        ref = linked[ds,seed]
        second = int(ref['redone'])
        seq = [r for r in records if r['fixture']==name]
        check(len(seq)==1+second and (not fail or second),'Attempt count')
        parent = ''
        for j,r in enumerate(seq,1):
            roster = ALL if j==1 else FOUR
            bad = (5,) if j==1 else ((4,) if fail else ())
            accepted = tuple(i for i in roster if i not in bad)
            action = 'retry' if j==1 and second else ('abort' if fail else 'release')
            check(r['dataset']==ds and int(r['seed'])==seed and int(r['attempt'])==j
                  and r['previous']==parent and r['reports']==ref['reports'] and r['weights']==ref['weights']
                  and r['scale']==ref['provisional' if j==1 else 'final'],'Bound attempt context')
            check(ints(r['roster'])==roster and int(r['uploads'])==len(roster)
                  and ints(r['invalid'])==bad and ints(r['accepted'])==accepted and r['action']==action,
                  'Unexpected check or retry')
            check(len(r['session'])==64 and r['session'] not in sessions
                  and len(r['evidence'])==64 and r['evidence'] not in evidence,'Session reuse')
            sessions.add(r['session'])
            parent = r['evidence']
            evidence.add(parent)
            n = len(roster)
            proof_unit.add(int(r['ciphertext_proof_bytes'])/n)
            share_unit.add(int(r['sealed_share_bytes'])/(n*(n-1)))
            if action!='release':
                check(not r['responders'] and not r['receipt'] and r['mass']==r['verified_rows']==
                      r['coordinates']=='0','Premature release')
            else:
                check(ints(r['responders'])==FOUR and r['mass']==ref['mass'] and r['verified_rows']=='2'
                      and r['coordinates']=='16' and len(r['receipt'])==64 and r['receipt'] not in digests,
                      'Wrong release')
                digests.add(r['receipt'])
                for k,x in enumerate(ints(ref['numerator']),1):
                    expected[name,k]=x
    check(len(proof_unit)==len(share_unit)==1 and min(proof_unit)>0 and min(share_unit)>0,
          'Byte counts inconsistent')
    for r in coords:
        k = r['fixture'],int(r['coordinate'])
        check(k in expected and int(r['reference'])==int(r['decrypted'])==expected.pop(k),
              'Decrypted coordinate mismatch')
    check(not expected,'Missing coordinate')
    return dict(encrypted_fixtures=len(names),attempts=len(records),released=len(digests),
                aborted=len(names)-len(digests),matched_encrypted_coordinates=len(coords),
                bytes_per_ciphertext_and_proof=int(next(iter(proof_unit))),sealed_share_bytes=int(next(iter(share_unit))))


def audit(root,previous=None,crypto=None,replay=False):
    cfg = config(root)
    expected = dict(limit=31,minimum=4,target=5,scales=list(SCALES),attack_start=2,bad_client=5,
                    overflow=32,split='non_iid',alpha=.5,client_clipping=False,evaluation='validation clients 1-4')
    check(all(cfg[k]==v for k,v in expected.items()) and cfg['rounds']>=2 and min(cfg['seeds'])>=0
          and all(len(set(v))==len(v)>0 for v in (cfg['datasets'],cfg['seeds'])), 'Settings')
    if previous:
        old = json.loads((previous/'config.json').read_text(encoding='utf-8'))
        check(old['rounds']==cfg['rounds'] and old['range_policy']=='fixed31-v1' and
              set(cfg['seeds'])<=set(old['seeds']) and set(cfg['datasets'])<=set(old['datasets']),
              'Previous trial settings')
    stats,pairs,linked = [],[],{}
    for ds in cfg['datasets']:
        check(cfg['input_sha256'][ds] == SETS[ds][2],'Input hash metadata')
        counts, paired = dataset(ds,cfg,root,previous,replay,linked)
        stats.append(counts)
        pairs.extend(paired)
        print(ds,counts['reencoded_rounds'],'re-encoded,',counts['new_scale_differences'],'mismatches',flush=True)
    summary = pd.DataFrame(stats)
    result = dict(status='PASS',training_runs=3*len(cfg['datasets'])*len(cfg['seeds']),
                  compared_previous=bool(previous),replayed_without_fifth=replay)
    for k in ('affected_rounds','original_scale_differences','new_scale_differences','reencoded_rounds',
              'extra_uploads','matched_coordinates','alternate_reports','coarse_report_retries'):
        result[k]=int(summary[k].sum())
    if crypto:
        result.update(secure(crypto,linked))
    for name,table in [('paired',pd.DataFrame(pairs)),('summary',summary)]:
        table.to_csv(root/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.12f')
    report_name = 'audit'+('_crypto' if crypto else '')+('_replay' if replay else '')+'.json'
    (root/report_name).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path,nargs='?',default=RUNS/'review')
    ap.add_argument('--previous',type=Path)
    ap.add_argument('--crypto',type=Path)
    ap.add_argument('--replay',action='store_true')
    a=ap.parse_args()
    with analysis_dir(a.directory, "review") as working:
        audit(working,a.previous,a.crypto,a.replay)


if __name__=='__main__':
    main()
