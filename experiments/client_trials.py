"""Matched public-data simulations of submission faults and local label noise."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from experiments.review import ALL, evaluate_attempt, reference, text
from fedfe.core.backend import init, md, model, np
from fedfe.core.output_data import save
from fedfe.datasets import vision
from fedfe.paths import CONFIGS, RUNS
from fedfe.range_check import fixed31
from fedfe.range_check.review import ScaleReview

DATASETS = ('MNIST', 'CIFAR-10', *md.SETS)
CASES = ('clean', 'overflow_1', 'unchecked_1', 'overflow_2', 'within_flip', 'label_shift')


def change_labels(sites, client, classes):
    """Fixed, cyclic relabeling of the selected training partition only."""
    changed = list(sites)
    x, y, xe, ye = sites[client-1]
    changed[client-1] = (x, (y+1) % classes, xe, ye)
    return changed


def encrypted_check(meta, head, delta, w, reports, invalid, attempts, z, mass):
    """One controlled PF-G1 comparison at the first affected step, with new identities."""
    from research.pf_g1.serial import pf_g1
    signers = pf_g1.identities()
    rule = ScaleReview(reports)
    evidence = []
    for no, (members, scale, accepted, action) in enumerate(attempts, 1):
        q = [fixed31.encode(delta[i-1], scale).tolist() if i in members else [0]*head.size for i in ALL]
        fx = dict(q=q, w=w.tolist(), round=2, scale=int(scale),
                  model_hash=sha256(head.astype('>f8').tobytes()).hexdigest())
        with pf_g1.pairing_guard():
            value, stats = pf_g1.run(fx, signers, invalid=invalid if no == 1 else (), review=rule)
        md.verify(rule.state == action and stats['admitted'] == text(accepted), 'PF-G1 roster')
        if action == 'release':
            md.verify(stats['outcome'] == 'ok' and stats['mass'] == mass
                      and stats['valid'] == stats['sent'] == len(accepted) and stats['key_rows'] == 2
                      and value == tuple(map(int, z)), 'PF-G1 output')
        else:
            md.verify(stats['outcome'] == action and value is None and
                      stats['valid'] == stats['sent'] == stats['key_rows'] == 0, 'Premature release')
        evidence.append(dict(**meta, step=2, attempt=no, scale=scale, members=text(members),
                             invalid_proof_ids=text(invalid) if no == 1 else '',
                             admitted=stats['admitted'], outcome=stats['outcome'], session=stats['session'],
                             sent=stats['sent'], key_rows=stats['key_rows'],
                             matched_coordinates=len(value) if value is not None else 0))
    return evidence


def simulate(job):
    ds, seed, rounds, client, pf = job
    is_vision = ds in vision.FILES
    if is_vision:
        sites, h0, p0, w = vision.init_vision(ds, seed)
        update = vision.update10
    else:
        sites, h0, p0, w = init(ds, 'non_iid', seed)
        update = model.local_updates
    # Each policy sees the very same clean checkpoint and evaluation samples.
    warm, private = update(sites, h0, p0)
    h0, p0, ok = fixed31.apply_personal(h0, p0, private, w, fixed31.encode_round(warm))
    md.verify(ok.all(), 'Five clean clients required at warm-up')
    peers = tuple(i for i in ALL if i != client)
    test_sites = [sites[i-1] for i in peers]
    changed_sites = change_labels(sites, client, 10 if is_vision else 2)
    split = 'test' if is_vision else 'validation'
    allocation = [dict(dataset=ds, seed=seed, client=i, train_n=len(s[1]),
                       eval_split=split, eval_n=len(s[3])) for i, s in enumerate(sites, 1)]
    runs, logs, checks = [], [], []
    for case in CASES:
        head, state = h0.copy(), list(p0)
        meta = dict(dataset=ds, seed=seed, client=client, case=case)
        source = changed_sites if case == 'label_shift' else sites
        invalid = ((client,) if case in ('overflow_1', 'unchecked_1') else
                   tuple(sorted((client, peers[-1]))) if case == 'overflow_2' else ())
        checked = case != 'unchecked_1'
        committed, rejected, retries, changed = 0, 0, 0, 0
        status = 'completed'
        for step in range(2, rounds+1):
            delta, candidate = update(source, head, state)
            if case == 'within_flip':
                delta[client-1] *= -1
            if any(fixed31.first_fit(x) == fixed31.NO_FIT for x in delta):
                status = 'preflight_no_fit'
                break
            batch = fixed31.encode_round(delta)
            if checked:
                tries, z, mass = evaluate_attempt(delta, w, batch.reports, invalid)
                accepted = tries[-1][2]
                scale = tries[-1][1]
                again = len(tries)-1
                md.verify(accepted == tuple(i for i in ALL if i not in invalid), 'Unexpected admission')
                if z is not None:
                    idx = np.asarray(accepted)-1
                    best, ref, total = reference(delta[idx], w[idx])
                    md.verify((scale, mass) == (best, total) and np.array_equal(ref, z),
                              'Wrong accepted-client weighted sum')
                if pf and step == 2:
                    checks.extend(encrypted_check(meta, head, delta, w, batch.reports,
                                                  invalid, tries, z, mass))
            else:
                # Deliberately unchecked plaintext control. No proof is generated for 32.
                q = batch.values.copy()
                q[client-1, 0] = 32
                z, mass, scale, accepted, again = w @ q, int(w.sum()), batch.scale, ALL, 0
            excluded = tuple(i for i in ALL if i not in accepted)
            real_flip = int(case == 'within_flip' and bool(batch.values[client-1].any()))
            logs.append(dict(**meta, step=step, overflow_ids=text(invalid), checked=int(checked),
                             scale_before=batch.scale, scale_final=scale, retry=again,
                             rejected_ids=text(excluded), accepted_ids=text(accepted),
                             included_ids=text(accepted) if z is not None else '',
                             mass=mass, committed=int(z is not None), nonzero_sign_change=real_flip))
            rejected += len(excluded)
            retries += again
            changed += real_flip
            if z is None:
                md.verify(len(accepted) < 4 and mass == 0, 'Unexpected stop')
                status = 'insufficient_contributors'
                break
            head = head + (z/(mass*scale)).reshape(head.shape)
            state = [candidate[i-1] if i in accepted else state[i-1] for i in ALL]
            committed += 1
        complete = committed == rounds-1
        scores = model.evaluate(test_sites, head, [state[i-1] for i in peers]) if complete else None
        runs.append(dict(**meta, eval_split=split, eval_ids=text(peers), status=status,
                         eval_n=sum(len(site[3]) for site in test_sites),
                         client_weight_pct=100*int(w[client-1])/int(w.sum()),
                         labels_changed_per_step=int(w[client-1]) if case == 'label_shift' else 0,
                         nonzero_sign_steps=changed, after_warmup_commits=committed,
                         rejected_submissions=rejected, retries=retries,
                         accuracy_pct=100*float(scores['accuracy']) if complete else '',
                         macro_f1_pct=100*float(scores['macro_f1']) if complete else ''))
    return runs, logs, allocation, checks


def summarize(runs):
    lookup = {(r['dataset'], r['seed'], r['client'], r['case']): r for r in runs}
    md.verify(len(lookup) == len(runs), 'Duplicate run')
    result = []
    for ds in dict.fromkeys(r['dataset'] for r in runs):
        for case in CASES:
            group = [r for r in runs if r['dataset'] == ds and r['case'] == case]
            ok = [r for r in group if r['status'] == 'completed']
            row = dict(dataset=ds, case=case, eval_split=group[0]['eval_split'],
                       completed=len(ok), stopped=len(group)-len(ok),
                       rejected_submissions=sum(r['rejected_submissions'] for r in group),
                       commits_after_warmup=sum(r['after_warmup_commits'] for r in group),
                       retries=sum(r['retries'] for r in group))
            for metric in ('accuracy', 'macro_f1'):
                key = metric + '_pct'
                row[key] = float(np.mean([r[key] for r in ok])) if ok else ''
                diffs = []
                for r in ok:
                    base = lookup[ds, r['seed'], r['client'], 'clean']
                    if base['status'] == 'completed':
                        diffs.append(r[key] - base[key])
                row['paired_n'] = len(diffs)
                row[metric + '_vs_clean_pp'] = float(np.mean(diffs)) if diffs else ''
            result.append(row)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    p.add_argument('--seeds', type=int, nargs='+', default=[101])
    p.add_argument('--rounds', type=int, default=10, help='Includes one shared clean warm-up round')
    p.add_argument('--client', type=int, choices=ALL, default=5)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--pf-check', action='store_true', help='Run PF-G1 for checked cases at step 2 of the first seed')
    p.add_argument('--out', type=Path, default=RUNS/'client-trials')
    a = p.parse_args()
    if min(a.seeds) < 0 or a.rounds < 2 or a.workers < 1 or any(
            len(set(items)) != len(items) for items in (a.seeds, a.datasets)):
        p.error('Use unique datasets and seeds, nonnegative seeds, positive workers and >=2 rounds')
    if a.pf_check:
        from research.pf_g1.serial import pf_g1  # Require optional dependencies before training.
    for ds in a.datasets:
        vision.ensure(ds)
    a.out.mkdir(parents=True, exist_ok=False)
    sources = json.loads((CONFIGS/'sources.json').read_text(encoding='utf-8'))
    cfg = dict(vars(a), cases=CASES, attack_start=2, alpha=.5, clients=5, minimum=4,
               limit=31, clipping=False, direction_verification=False, numpy=np.__version__,
               input_sha256={ds: (sources[ds]['files'][0]['sha256'] if ds in vision.FILES
                                   else sources[ds]['sha256']) for ds in a.datasets})
    (a.out/'config.json').write_text(json.dumps(cfg, indent=2, default=str)+'\n', encoding='utf-8')
    jobs = [(ds, s, a.rounds, a.client, a.pf_check and s == a.seeds[0])
            for ds in a.datasets for s in a.seeds]
    combined = [[], [], [], []]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, (job, rows) in enumerate(zip(jobs, pool.map(simulate, jobs), strict=True), 1):
            for bucket, part in zip(combined, rows, strict=True):
                bucket.extend(part)
            print(i, '/', len(jobs), job[0], job[1], flush=True)
    md.verify(len({r['session'] for r in combined[3]}) == len(combined[3]), 'Session ID reuse')
    for name, rows in zip(('runs', 'rounds', 'sites', 'pf_checks'), combined, strict=True):
        save(a.out, name + '.csv', rows)
    save(a.out, 'summary.csv', summarize(combined[0]))
    (a.out/'FINISHED.txt').write_text('complete\n', encoding='utf-8')
    print('Saved', a.out)


if __name__ == '__main__':
    main()
