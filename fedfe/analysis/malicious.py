"""Offline checks for the paired MedMNIST submission trials and optional secure sessions."""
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
from fedfe.paths import RESULTS, RUNS
from fedfe.range_check.fixed31 import POLICY_ID, SCALES

CASES = ('clean', 'overflow_1', 'unchecked_1', 'overflow_2', 'unchecked_2', 'within_flip')
FULL = (1, 2, 3, 4, 5)
METRICS = tuple(f'{m}_{n}_pct' for n in (5, 4, 3) for m in ('accuracy', 'macro_f1'))


def ints(field):
    return tuple(map(int, field.split()))


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def config(root):
    check((root/'FINISHED.txt').is_file(), f'Incomplete experiment {root}')
    cfg = json.loads((root/'config.json').read_text(encoding='utf-8'))
    check(cfg['range_policy'] == POLICY_ID and cfg['direction_verification'] is False, 'Policy')
    check(cfg['datasets'] and len(set(cfg['datasets'])) == len(cfg['datasets'])
          and set(cfg['datasets']) <= set(SETS), 'Datasets')
    return cfg


def check_round(r, w):
    case, step = r['case'], int(r['step'])
    bad = () if step == 1 or case == 'clean' else ((4, 5) if case.endswith('_2') else (5,))
    outside = bad if case != 'within_flip' else ()
    blocked = outside if case.startswith('overflow') else ()
    accepted = tuple(i for i in FULL if i not in blocked)
    included = accepted if len(accepted) >= 4 else ()
    mass = sum(w[i-1] for i in included)
    changed = ints(r['changed_ids'])
    check(ints(r['attack_ids']) == bad and (changed == bad or
          (case == 'within_flip' and not changed)), 'Wrong injection')
    check(ints(r['outside_ids']) == outside and ints(r['rejected_ids']) == blocked, 'Wrong rejection')
    check(ints(r['accepted_ids']) == accepted and ints(r['included_ids']) == included, 'Wrong members')
    peak = int(r['peak_before'])
    check(0 <= peak <= 31 and int(r['peak_submitted']) == (32 if outside else peak)
          and int(r['scale']) in SCALES and int(r['limit']) == 31, 'Incorrect range record')
    check(int(r['committed']) == int(bool(included)) and int(r['committed_weight']) == mass, 'Wrong mass')
    z = ints(r['numerator'])
    if included:
        check(len(z) == 16 and max(map(abs, z)) <= (32 if outside and not blocked else 31)*mass
              and r['max_integer_error'] == '0', 'Invalid committed aggregate')
    else:
        check(not z and not r['max_integer_error'], 'Unexpected aggregate on abort')
    return dict(injected=len(bad), changed=len(changed), outside=len(outside), rejected=len(blocked),
                committed=int(bool(included)), affected=int(bool(bad)), continued=int(bool(bad and included)))


def dataset(root, ds, cfg, linked, groups, pairs):
    path = root/ds
    steps, seeds = cfg['rounds'], cfg['seeds']
    grid = set(product(seeds, CASES))
    sites = pd.read_csv(path/'sites.csv').set_index(['seed', 'client'], verify_integrity=True).sort_index()
    check(set(sites.index) == set(product(seeds, FULL)) and sites.dataset.eq(ds).all(), 'Site grid')
    check((sites.n_train >= 25).all() and (sites.n_val > 0).all(), 'Empty site')
    weights = {}
    for seed in seeds:
        loc = sites.loc[seed]
        check(tuple(loc[['n_train', 'n_val']].sum()) == SETS[ds][0][:2], 'Partition totals')
        weights[seed] = tuple(int(i) for i in loc.n_train)
    runs = pd.read_csv(path/'runs.csv').set_index(['seed','case'], verify_integrity=True)
    check(set(runs.index) == grid and runs.dataset.eq(ds).all(), 'Incorrect run grid')
    # The archived Dynamic5 scores are a reference only for its exact training grid.
    if steps == 50 and set(seeds) <= set(range(101,131)):
        old = RESULTS/'dynamic'/ds
        prior = pd.read_csv(old/'runs.csv').query('target==5').set_index('seed').loc[seeds]
        current = runs.xs('clean', level='case').loc[seeds]
        check(np.allclose(prior[['accuracy_pct','macro_f1_pct']], current[['accuracy_5_pct','macro_f1_5_pct']],
                          atol=1e-10, rtol=0), 'Clean reference mismatch')
        counts = pd.read_csv(old/'sites.csv').set_index(['seed','client']).loc[sites.index]
        check(np.array_equal(counts[['n_train','n_eval']], sites[['n_train','n_val']]), 'Site mismatch')
    records = {k: {} for k in grid}
    for r in read(path/'rounds.csv'):
        k, step = (int(r['seed']), r['case']), int(r['step'])
        check(r['dataset'] == ds and k in grid and step not in records[k], 'Unexpected or duplicate round')
        records[k][step] = r
    for case in CASES:
        counter = []
        for seed in seeds:
            key = (seed, case)
            end, trace = runs.loc[key], records[key]
            abort = case == 'overflow_2'
            length = 2 if abort else steps
            check(set(trace) == set(range(1,length+1)) and end.attempts == length, 'Round grid')
            check(end.commits == length-int(abort) and
                  end.status == ('insufficient_contributors' if abort else 'completed'), 'Run status')
            for m in METRICS:
                check(pd.isna(end[m]) if abort else 0 <= end[m] <= 100, 'Incorrect result metric')
            for step, r in trace.items():
                counter.append(check_round(r, weights[seed]))
                if step in (1,2):
                    origin = records[seed,'clean'][step]
                    fields = ['scale', 'peak_before'] + (['numerator'] if step == 1 else [])
                    check(all(r[k]==origin[k] for k in fields), 'Unpaired warm-up or preflight')
            if case in ('overflow_1', 'overflow_2'):
                linked[ds,seed,case] = (weights[seed], trace[2])
        c = pd.DataFrame(counter).sum().to_dict()
        final = runs.xs(case, level='case')
        groups.append(dict(dataset=ds, case=case, runs=len(final), completed=int(final.status.eq('completed').sum()),
                           attempts=len(counter), **c, **{m:final[m].mean() for m in METRICS}))
    contrasts = [('overflow_1','unchecked_1',4), ('overflow_1','clean',4),
                 ('unchecked_1','clean',4), ('within_flip','clean',4), ('unchecked_2','clean',3)]
    for left, right, n in contrasts:
        for metric in ('accuracy','macro_f1'):
            col = f'{metric}_{n}_pct'
            a, b = (runs.xs(case,level='case')[col].sort_index() for case in (left,right))
            diff = a - b
            half = t.ppf(.975, len(diff)-1)*diff.std()/np.sqrt(len(diff)) if len(diff)>1 else np.nan
            pairs.append(dict(dataset=ds, metric=metric, first=left, second=right, clients=' '.join(
                map(str,FULL[:n])), n_pairs=len(diff), first_pct=a.mean(), second_pct=b.mean(),
                delta_pp=diff.mean(), low95_pp=diff.mean()-half, high95_pp=diff.mean()+half,
                higher=int((diff>0).sum()), equal=int((diff==0).sum()), lower=int((diff<0).sum())))


def secure(root, linked):
    cfg = config(root)
    seed = cfg['seed']
    check(cfg['plaintext_warmup']==1 and set(cfg['cases']) <= {1,2}
          and len(set(cfg['cases']))==len(cfg['cases'])>0, 'Crypto settings')
    targets = {(d, seed, (5,) if k == 1 else (4,5)) for d,k in product(cfg['datasets'],cfg['cases'])}
    rows = read(root/'sessions.csv')
    coordinates = read(root/'coordinates.csv') if (root/'coordinates.csv').exists() else []
    expected_coords, digests = {}, set()
    for r in rows:
        ds, s, bad = r['dataset'], int(r['seed']), ints(r['invalid_ids'])
        check((ds,s,bad) in targets, 'Unexpected encrypted session')
        targets.remove((ds,s,bad))
        key = (ds,s,f'overflow_{len(bad)}')
        check(key in linked, 'Include matching dataset and seed in the plaintext runs')
        w, ref = linked[key]
        accepted = tuple(i for i in FULL if i not in bad)
        check(ints(r['checked']) == ints(r['uploads']) == FULL and ints(r['accepted']) == accepted,
              'Missing, repeated or incorrectly verified upload')
        check(ints(r['sample_weights']) == w and r['weight_sum'] == ref['committed_weight']
              and r['scale'] == ref['scale'] and r['limit']=='31' and r['model_step']=='2'
              and r['session_round']=='1' and r['committed']==ref['committed'], 'Wrong round or mass')
        if len(bad)==1:
            check(ints(r['responders']) == accepted and r['key_rows_verified']=='2'
                  and r['equal_coordinates']=='16' and r['max_abs_error']=='0'
                  and len(r['digest'])==64 and r['digest'] not in digests, 'Invalid completion')
            digests.add(r['digest'])
            # Same first step and honest updates. These are the independently logged
            # coordinates from the rejected-overflow training trajectory, step 2.
            for j, v in enumerate(ints(ref['numerator']),1):
                expected_coords[ds,s,bad,j] = v
        else:
            check(not r['responders'] and r['key_rows_verified']=='0' and not r['digest']
                  and r['equal_coordinates']=='0' and not r['max_abs_error'], 'Unsafe release on abort')
    check(not targets, 'Incomplete encrypted session grid')
    for r in coordinates:
        key = (r['dataset'], int(r['seed']), ints(r['invalid_ids']), int(r['coordinate']))
        check(key in expected_coords and int(r['decrypted'])==int(r['reference'])==expected_coords.pop(key)
              and int(r['abs_error'])==0, 'Coordinate mismatch')
    check(not expected_coords, 'Missing coordinate')
    return dict(secure_sessions=len(rows), secure_commits=len(digests),
                secure_aborts=len(rows)-len(digests), matched_coordinates=len(coordinates))


def audit(root, crypto=None):
    cfg = config(root)
    required = dict(attack_start=2, overflow_value=32, clients=5, minimum=4, target=5, split='non_iid',
                    alpha=.5, evaluation='validation', client_clipping=False, cases=list(CASES))
    check(all(cfg.get(k)==v for k,v in required.items()) and cfg['rounds']>=2 and cfg['seeds']
          and len(set(cfg['seeds']))==len(cfg['seeds']) and min(cfg['seeds'])>=0, 'Trial configuration')
    linked, groups, pairs = {}, [], []
    for ds in cfg['datasets']:
        check(cfg['input_sha256'][ds] == SETS[ds][2], 'Input hash metadata')
        dataset(root, ds, cfg, linked, groups, pairs)
    summary = pd.DataFrame(groups)
    result = dict(status='PASS', trajectories=int(summary.runs.sum()), completed=int(summary.completed.sum()),
                  attempts=int(summary.attempts.sum()), commits=int(summary.committed.sum()))
    if crypto is not None:
        result.update(secure(crypto, linked))
    for name, frame in [('summary',summary), ('paired',pd.DataFrame(pairs))]:
        frame.to_csv(root/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.9f')
    name = 'audit.json' if crypto is None else 'audit_with_crypto.json'
    (root/name).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(summary[['dataset','case','completed','rejected','continued','accuracy_4_pct']].round(3).to_string(index=False))
    print(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path, nargs='?', default=RUNS/'malicious')
    ap.add_argument('--crypto', type=Path)
    a = ap.parse_args()
    with analysis_dir(a.directory, "malicious") as working:
        audit(working, a.crypto)


if __name__ == '__main__':
    main()
