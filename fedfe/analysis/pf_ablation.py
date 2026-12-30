"""Audit PF-G1 policy runs. Compare encrypted steps with the matching plaintext prefix."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from experiments.pf_ablation import ARMS
from fedfe.core.output_data import save
from fedfe.paths import RESULTS, ROOT
from fedfe.range_check.fixed31 import SCALES

ARCHIVE = ROOT / 'research/pf_g1/ablation'
SCORES = ('accuracy_4_pct', 'macro_f1_4_pct')
COST = ('payload_B', 'wall_ms', 'cpu_ms')
ENDPOINT = ('dataset', 'seed', 'arm', 'status', 'completed', *SCORES)
GROUPS = ('plain', 'encrypted', 'long', 'breast104', 'pneumonia105')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def index(rows, *fields):
    by_key = {tuple(r[f] for f in fields): r for r in rows}
    check(len(by_key) == len(rows), 'Duplicate key: ' + ', '.join(fields))
    return by_key


def config(path, archived=False):
    check(archived or (path / 'FINISHED.txt').is_file(), 'Incomplete run')
    cfg = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    check(cfg['policy'] == 'pf-g1-ablation-v1' and tuple(cfg['arms']) == ARMS and
          cfg['rounds'] >= 2 and cfg['mode'] in ('plain', 'encrypted') and
          cfg['fixed'] == 128 and cfg['limit'] == 31 and tuple(cfg['scales']) == SCALES and
          cfg['target'] == 5 and cfg['minimum'] == 4 and cfg['bad_client'] == 5 and
          cfg['attack_start'] == 2 and cfg['warmup'] == 'plain' and
          cfg['split'] == 'non_iid' and cfg['alpha'] == .5 and not cfg['direction_verification'] and
          cfg['fault'] == ('invalid_proof' if cfg['mode'] == 'encrypted' else 'overflow_32') and
          all(cfg[k] and len(cfg[k]) == len(set(cfg[k])) for k in ('seeds', 'datasets')),
          'Unexpected configuration')
    return cfg


def check_round(row):
    arm = row['arm']
    w = list(map(int, row['weights'].split()))
    z = list(map(int, row['numerator'].split()))
    first, last, best = (int(row[f]) for f in ('initial', 'final', 'oracle'))
    check(len(w) == 5 and min(w) > 0 and sum(w[:4]) == int(row['mass']) and
          len(z) == 16 and max(map(abs, z)) <= 31 * sum(w[:4]), 'Invalid weights or sum')
    if arm == 'fixed128':
        check(first == last == 128 and not row['reports'], 'Fixed policy changed')
    else:
        fit = list(map(int, row['reports'].split()))
        check(len(fit) == 5 and 1 <= min(fit) <= max(fit) <= len(SCALES)
              and first == SCALES[max(fit)-1] and best == SCALES[max(fit[:4])-1],
              'Scale disagrees with reports')
    check(last == (best if arm == 'review' else first) and best in SCALES and
          int(row['retry']) == int(arm == 'review' and best > first), 'Incorrect retry or final scale')
    check(0 <= float(row['aggregate_mae']) <= .5 / last + 1e-12, 'Invalid aggregate MAE')
    if arm == 'review':
        check(row['aggregate_mae'] == row['review_mae'], 'Reviewed replay mismatch')
        for a, scale in zip(ARMS, (128, first, best), strict=True):
            v = row[a + '_mae']
            check((a == 'fixed128' and best < 128 and not v) or
                  (best >= scale and 0 <= float(v) <= .5 / scale + 1e-12), 'Bad replay')


def check_attempt(row, a, number, sessions):
    first = number == 1
    retry = first and row['retry'] == '1'
    check(len(a['session']) == 64 and a['session'] not in sessions, 'Invalid or repeated session')
    sessions.add(a['session'])
    check(all(row[k] == a[k] for k in ('dataset', 'seed', 'arm', 'step', 'model_hash',
                                        'input_hash', 'mass')) and int(a['attempt']) == number
          and a['members'] == ('1 2 3 4 5' if first else '1 2 3 4')
          and a['admitted'] == '1 2 3 4' and a['scale'] == row['initial' if first else 'final'],
          'Wrong encrypted attempt')
    check((a['outcome'], a['sent'], a['valid'], a['key_rows']) ==
          (('retry', '0', '0', '0') if retry else ('ok', '4', '4', '2')), 'Release gate failed')
    sizes = tuple(int(a[k]) for k in ('vector_B', 'proof_B', 'sealed_B'))
    check(sizes == ((3840, 74720, 1840) if first else (3072, 59776, 1104)), 'Payload mismatch')
    times = [float(a[k]) for k in COST[1:]]
    check(all(isfinite(v) and v > 0 for v in times), 'Invalid protocol time')
    return sum(sizes), *times


def crosscheck_paper(ds, path, cfg):
    """Verify both historical trajectories and the fixed-input error columns."""
    old = RESULTS / 'blocksys'
    source = old / 'review' / ds
    steps = index(read(source / 'rounds.csv'), 'seed', 'case', 'step')
    finals = index(read(source / 'runs.csv'), 'seed', 'case')
    fixed = index([r for r in read(old / 'fixed_replay.csv') if r['dataset'] == ds], 'seed', 'step')
    cases = dict(initial='original', review='reviewed')
    for seed in map(str, cfg['seeds']):
        folder = path / ds / seed
        for r in read(folder / 'rounds.csv'):
            if r['arm'] not in cases:
                continue
            other = steps[seed, cases[r['arm']], r['step']]
            check(all(r[k] == other[k] for k in ('weights', 'reports', 'mass', 'numerator',
                                                 'final', 'oracle')) and r['initial'] == other['provisional']
                  and r['retry'] == other['redone'], 'Historical trajectory differs')
            if r['arm'] == 'review':
                prev = fixed[seed, r['step']]
                for name, scale in zip(ARMS, ('128', r['initial'], r['final']), strict=True):
                    check(isclose(float(r[name + '_mae']), float(prev['aggregate_mae_' + scale]),
                                  abs_tol=1e-14, rel_tol=0), 'Historical replay differs')
        if cfg['rounds'] == 50:
            for r in read(folder / 'runs.csv'):
                if r['arm'] in cases:
                    ref = finals[seed, cases[r['arm']]]
                    check(all(isclose(float(r[k]), float(ref[k]), abs_tol=1e-10, rel_tol=0)
                              for k in SCORES), 'Historical evaluation differs')


def fingerprint(rows):
    return sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def records(path, cfg, archived):
    """Read raw shards or their compact encrypted archive, grouped by partition."""
    fields = ('runs', 'rounds', 'attempts')
    groups = defaultdict(lambda: {k: [] for k in fields})
    if archived:
        for k in fields:
            name = 'per_seed' if k == 'runs' else k
            for row in read(path / (name + '.csv')):
                groups[row['dataset'], row['seed']][k].append(
                    {i: row[i] for i in ENDPOINT} if k == 'runs' else row)
    for ds, seed in product(cfg['datasets'], map(str, cfg['seeds'])):
        if archived:
            yield ds, seed, groups.pop((ds, seed))
        else:
            files = {k: path / ds / seed / (k + '.csv') for k in fields}
            yield ds, seed, {k: read(f) if f.is_file() else [] for k, f in files.items()}
    check(not groups, 'Unexpected archive partition')


def collect(path, cfg, against=None, *, archived=False):
    encrypted = cfg['mode'] == 'encrypted'
    sessions, per_seed = set(), []
    if against:
        other = config(against)
        check(encrypted and other['mode'] == 'plain' and other['rounds'] >= cfg['rounds'],
              'Expected a plaintext run covering the encrypted steps')
    for ds, seed, raw in records(path, cfg, archived):
        runs = index(raw['runs'], 'arm')
        steps = index(raw['rounds'], 'arm', 'step')
        costs = index(raw['attempts'], 'arm', 'step', 'attempt')
        check(set(runs) == set((a,) for a in ARMS), 'Missing policy')
        check(len({(r['model_hash'], r['input_hash'], r['weights']) for r in steps.values()
                   if r['step'] == '2'}) <= 1, 'Unmatched warm-up')
        if against:
            target = against / ds / seed
            expected = index([r for r in read(target / 'rounds.csv')
                              if int(r['step']) <= cfg['rounds']], 'arm', 'step')
            check(steps == expected, 'Encrypted steps differ from plaintext')
            if other['rounds'] == cfg['rounds']:
                check(runs == index(read(target / 'runs.csv'), 'arm'), 'Endpoint scores differ')
        for arm in ARMS:
            run = runs[arm,]
            n = int(run['completed'])
            done = n == cfg['rounds'] - 1
            check(run['dataset'] == ds and run['seed'] == seed and 0 <= n < cfg['rounds']
                  and run['status'] == ('ok' if done else 'infeasible') and
                  all(0 <= float(run[k]) <= 100 if done else not run[k] for k in SCORES),
                  'Invalid endpoint')
            rows, totals = [], []
            for step in map(str, range(2, n + 2)):
                row = steps.pop((arm, step))
                check(row['dataset'] == ds and row['seed'] == seed, 'Misplaced round')
                check_round(row)
                rows.append(row)
                if encrypted:
                    for no in range(1, 2 + int(row['retry'])):
                        totals.append(check_attempt(row, costs.pop((arm, step, str(no))), no, sessions))
            values = dict(step2_sha256=fingerprint(rows[:1]), trace_sha256=fingerprint(rows),
                          retries=sum(int(r['retry']) for r in rows),
                          below_oracle=sum(r['final'] != r['oracle'] for r in rows),
                          trajectory_mae=mean(float(r['aggregate_mae']) for r in rows) if n else '')
            for name in ARMS:
                k = name + '_mae'
                values[k] = mean(float(r[k]) for r in rows) if rows and all(r[k] for r in rows) else ''
            for i, k in enumerate(COST):
                values[k] = sum(t[i] for t in totals) if totals else ''
            per_seed.append(dict(**run, **values))
        check(not steps and not costs, 'Unaccounted steps or attempts')
    return per_seed


def describe(rows):
    """Inference unit is a partition seed, never a coordinate or a training round."""
    data = index(rows, 'dataset', 'seed', 'arm')
    overall, pairs = [], []
    for ds in sorted({r['dataset'] for r in rows}):
        seeds = sorted({r['seed'] for r in rows if r['dataset'] == ds}, key=int)
        for a in ARMS:
            all_rows = [data[ds, s, a] for s in seeds]
            ok = [r for r in all_rows if r['status'] == 'ok']
            replay = [data[ds, s, 'review'] for s in seeds if data[ds, s, 'review']['status'] == 'ok'
                      and data[ds, s, 'review'][a + '_mae'] != '']
            n = sum(int(r['completed']) for r in all_rows)
            retries = sum(int(r['retries']) for r in all_rows)
            row = dict(dataset=ds, arm=a, complete=len(ok), infeasible=len(seeds)-len(ok),
                       steps=n, retries=retries, retry_pct=100*retries/n if n else '',
                       extra_submissions=4*retries,
                       below_oracle=sum(int(r['below_oracle']) for r in all_rows),
                       matched_seeds=len(replay), matched_mae=mean(float(r[a + '_mae']) for r in replay)
                       if replay else '')
            for k in ('trajectory_mae', *SCORES):
                row[k] = mean(float(r[k]) for r in ok) if ok else ''
            for k in COST:
                counts = [float(r[k]) for r in all_rows if r[k] != '']
                row[k + '_total'] = sum(counts) if counts else ''
                row[k + '_per_step'] = sum(counts)/n if counts else ''
            overall.append(row)
        for base in ARMS[:2]:
            for k in ('matched_mae', *SCORES):
                diffs = []
                for s in seeds:
                    x, y = data[ds, s, 'review'], data[ds, s, base]
                    if k == 'matched_mae':
                        if x['status'] == 'ok' and x[base + '_mae'] != '':
                            diffs.append(float(x['review_mae']) - float(x[base + '_mae']))
                    elif x['status'] == y['status'] == 'ok':
                        diffs.append(float(x[k]) - float(y[k]))
                if not diffs:
                    continue
                n, avg = len(diffs), mean(diffs)
                half = float(t.ppf(.975, n-1))*stdev(diffs)/sqrt(n) if n > 1 else None
                pairs.append(dict(dataset=ds, comparison='review-' + base, metric=k, n=n,
                                  difference=avg, lo95=avg-half if n>1 else '', hi95=avg+half if n>1 else '',
                                  lower=sum(d<0 for d in diffs), equal=diffs.count(0),
                                  higher=sum(d>0 for d in diffs)))
    return overall, pairs


def compare_table(prior, generated, label):
    check(len(prior) == len(generated), 'Missing archive rows: ' + label)
    for x, y in zip(prior, generated, strict=True):
        check(set(x) == set(y) and all(x[k] == str(v) or
              (isinstance(v, float) and isclose(float(x[k]), v, rel_tol=1e-12, abs_tol=1e-15))
              for k, v in y.items()), 'Archive differs: ' + label)


def audit_archive():
    baseline = {}
    for label in GROUPS:
        folder = ARCHIVE / label
        cfg = config(folder, archived=True)
        rows = read(folder / 'per_seed.csv')
        table = index(rows, 'dataset', 'seed', 'arm')
        check(set(table) == set(product(cfg['datasets'], map(str, cfg['seeds']), ARMS)),
              'Unexpected archive cohort')
        if label == 'plain':
            baseline = table
            check(cfg['mode'] == 'plain' and cfg['rounds'] == 50 and len(rows) == 270
                  and all(r['completed'] == '49' and r['status'] == 'ok' for r in rows),
                  'Unexpected plaintext cohort')
        else:
            check(cfg['mode'] == 'encrypted' and cfg['rounds'] in (2, 50), 'Unexpected archive mode')
            compare_table(rows, collect(folder, cfg, archived=True), label)
            for key, row in table.items():
                fields = ('step2_sha256',) if cfg['rounds'] == 2 else ('trace_sha256', *SCORES)
                check(all(row[f] == baseline[key][f] for f in fields), 'Encrypted trace differs')
        summary, paired = describe(rows)
        for name, generated in (('summary', summary), ('paired', paired)):
            compare_table(read(folder / (name + '.csv')), generated, label + '/' + name)
        print('PASS', label, len(rows), 'policy runs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='Raw run directory, otherwise check the archived summaries')
    parser.add_argument('--against', type=Path, help='Plaintext run for a step-by-step encrypted comparison')
    parser.add_argument('--paper', action='store_true', help='Compare to the existing BlockSys records')
    parser.add_argument('--out', type=Path, help='New directory for summaries')
    a = parser.parse_args()
    if not a.run:
        if a.out or a.against or a.paper:
            parser.error('Supply --run when checking local files')
        audit_archive()
        return
    cfg = config(a.run)
    seeds = collect(a.run, cfg, a.against)
    if a.paper:
        for ds in cfg['datasets']:
            crosscheck_paper(ds, a.run, cfg)
    summary, paired = describe(seeds)
    out = a.out or a.run / 'report'
    out.mkdir(parents=True, exist_ok=False)
    save(out, 'per_seed.csv', seeds)
    save(out, 'summary.csv', summary)
    save(out, 'paired.csv', paired)
    if cfg['mode'] == 'encrypted':
        for k in ('rounds', 'attempts'):
            save(out, k + '.csv', [r for _, _, raw in records(a.run, cfg, False) for r in raw[k]])
    (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
    print('PASS', len(seeds), 'policy runs,', sum(r['steps'] for r in summary), 'steps,',
          sum(r['retries'] for r in summary), 'retries. Saved', out)


if __name__ == '__main__':
    main()
