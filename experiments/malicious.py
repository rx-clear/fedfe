"""Paired five-client medical trials. Only the submitted integers change after preflight."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

from fedfe.core.backend import init, md, model, np
from fedfe.core.output_data import save
from fedfe.paths import RUNS
from fedfe.range_check.fixed31 import POLICY_ID, MINIMUM, LIMIT, apply_personal, encode_round

# The unchecked arm is a plaintext ablation. It does not invoke the proof backend.
CASES = ('clean', 'overflow_1', 'unchecked_1', 'overflow_2', 'unchecked_2', 'within_flip')
ALL = (1, 2, 3, 4, 5)


def ids(indexes):
    return ' '.join(map(str, indexes))


def submitted(batch, case, step):
    """Use a copy so the experiment retains an independent unmodified reference."""
    if case not in CASES:
        raise ValueError('Unknown scenario')
    q = batch.values.copy()
    bad = ()
    if step >= 2 and case != 'clean':
        bad = (4, 5) if case.endswith('_2') else (5,)
        if case == 'within_flip':
            q[4] = -q[4]
        else:
            for i in bad:
                q[i-1, 0] = LIMIT + 1
    return replace(batch, values=q), bad


def train(job):
    ds, seed, steps = job
    sites, head0, state0, w = init(ds, 'non_iid', seed)
    md.verify(len(w) == 5 and head0.size == 16 and (w > 0).all(), 'Expected five clients')
    meta = dict(dataset=ds, seed=seed)
    allocation = [dict(**meta, client=i, n_train=len(site[1]), n_val=len(site[3]))
                  for i, site in enumerate(sites, 1)]
    runs, trace = [], []
    for case in CASES:
        head, state = head0.copy(), list(state0)
        checked = not case.startswith('unchecked')
        label = dict(**meta, case=case)
        commits = 0
        for step in range(1, steps+1):
            delta, local = model.local_updates(sites, head, state)
            baseline = encode_round(delta, target=5)
            md.verify(baseline.limit == 31 and baseline.clipped == 0 and baseline.accepted().all(),
                      'Expected all original updates to fit')
            msg, bad = submitted(baseline, case, step)
            changed = tuple(i for i in ALL if not np.array_equal(msg.values[i-1], baseline.values[i-1]))
            if checked:
                new, next_state, mask = apply_personal(head, state, local, w, msg)
            else:
                mask = np.ones(5, dtype=bool)
                new = head + (w @ msg.values / (w.sum()*msg.scale)).reshape(head.shape)
                next_state = local
            accepted = tuple(i for i in ALL if mask[i-1])
            outside = tuple(i for i in ALL if not msg.accepted()[i-1])
            expected_outside = () if case == 'within_flip' else bad
            excluded = expected_outside if checked else ()
            expected = tuple(i for i in ALL if i not in excluded)
            md.verify(outside == expected_outside and accepted == expected, 'Wrong accepted set')
            commit = len(accepted) >= MINIMUM
            included = accepted if commit else ()
            mass = sum(int(w[i-1]) for i in included)
            numerator, diff = '', ''
            if commit:
                # Calculate the reference without calling the receiver or using its mask.
                # For checked overflow, use the original honest updates exclusively.
                source = baseline.values if excluded else msg.values
                ref = np.array([sum(int(w[i-1])*int(source[i-1,j]) for i in expected)
                                for j in range(head.size)], dtype=np.int64)
                actual = w[mask] @ msg.values[mask]
                diff = int(abs(actual-ref).max())
                md.verify(diff == 0 and np.array_equal(new, head + (ref/(mass*msg.scale)).reshape(head.shape)),
                          'Weighted update mismatch')
                numerator = ids(actual)
                commits += 1
            else:
                md.verify(new is head and next_state is state, 'Aborted update changed model')
            md.verify(all(next_state[i-1] is (local[i-1] if i in included else state[i-1]) for i in ALL),
                      'Wrong private state')
            trace.append(dict(**label, step=step, scale=msg.scale, limit=msg.limit,
                              attack_ids=ids(bad), changed_ids=ids(changed),
                              peak_before=baseline.raw_peak, peak_submitted=int(abs(msg.values).max()),
                              outside_ids=ids(outside), rejected_ids=ids(i for i in ALL if i not in accepted),
                              accepted_ids=ids(accepted), included_ids=ids(included), committed=int(commit),
                              committed_weight=mass, numerator=numerator, max_integer_error=diff))
            head, state = new, next_state
            if not commit:
                break
        complete = commits == steps
        record = dict(**label, attempts=step, commits=commits,
                      status='completed' if complete else 'insufficient_contributors')
        # Compare identical validation subsets, including for the clean reference.
        for n in (5, 4, 3):
            scores = model.evaluate(sites[:n], head, state[:n]) if complete else None
            for k in ('accuracy', 'macro_f1'):
                record[f'{k}_{n}_pct'] = 100*float(scores[k]) if complete else ''
        runs.append(record)
    return trace, runs, allocation


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', nargs='+', choices=list(md.SETS), default=list(md.SETS))
    ap.add_argument('--seeds', nargs='+', type=int, default=list(range(101,131)))
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--out', type=Path, default=RUNS/'malicious')
    a = ap.parse_args()
    if (a.workers < 1 or a.rounds < 2 or min(a.seeds) < 0 or
            any(len(v) != len(set(v)) for v in (a.seeds, a.datasets))):
        ap.error('Need unique tasks and seeds, nonnegative seeds, positive workers and at least 2 rounds')
    for ds in a.datasets:
        md.ensure_file(ds)
    a.out.mkdir(parents=True, exist_ok=False)
    cfg = dict(vars(a), cases=CASES, clients=5, minimum=MINIMUM, target=5, range_policy=POLICY_ID,
               attack_start=2, overflow_value=32, alpha=.5, evaluation='validation',
               split='non_iid', direction_verification=False, client_clipping=False, numpy=np.__version__,
               input_sha256={ds:md.SETS[ds][2] for ds in a.datasets})
    (a.out/'config.json').write_text(json.dumps(cfg, default=str, indent=2), encoding='utf-8')
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for ds in a.datasets:
            dest = a.out/ds
            dest.mkdir()
            logs, runs, sites = [], [], []
            for pos, (rr, end, loc) in enumerate(pool.map(train, [(ds,s,a.rounds) for s in a.seeds]),1):
                logs.extend(rr)
                runs.extend(end)
                sites.extend(loc)
                print(ds, pos, '/', len(a.seeds), flush=True)
            save(dest, 'rounds.csv', logs)
            save(dest, 'runs.csv', runs)
            save(dest, 'sites.csv', sites)
    (a.out/'FINISHED.txt').write_text('complete\n', encoding='utf-8')


if __name__ == '__main__':
    main()
