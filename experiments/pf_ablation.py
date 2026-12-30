"""Compare three scale policies after the same clean, five-client warm-up."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from experiments.review import ALL, FOUR, reference, text
from fedfe.core.backend import init, md, model, np
from fedfe.core.output_data import save
from fedfe.paths import RUNS
from fedfe.range_check import fixed31
from fedfe.range_check.review import ScaleReview

ARMS = ('fixed128', 'initial', 'review')


def digest(array):
    return sha256(array.astype('>f8').tobytes()).hexdigest()


def error(z, mass, scale, truth):
    return float(np.mean(np.abs(np.asarray(z) / (mass * scale) - truth)))


def replay(delta, weights, truth, initial, oracle):
    """Hold the reviewed trajectory's four accepted updates fixed."""
    result = {}
    for name, scale in zip(ARMS, (128, initial, oracle), strict=True):
        q = fixed31.encode(delta[:4], scale)
        result[name + '_mae'] = (error(weights[:4] @ q, int(weights[:4].sum()), scale, truth)
                                 if np.abs(q).max() <= 31 else '')
    return result


def aggregate(key, delta, weights, batch, signers):
    """Reuse cached updates. Check the real or simulated receiver before committing."""
    arm = key['arm']
    rule = ScaleReview(batch.reports) if arm == 'review' else None
    scale = batch.scale
    attempts = []
    for no in (1, 2):
        members = rule.members if rule else ALL
        scale = rule.scale if rule else batch.scale
        bad = (5,) if no == 1 else ()
        q = fixed31.encode(delta[:len(members)], scale)
        md.verify(np.abs(q).max() <= 31, 'Out-of-range input before fault injection')
        if signers is None:
            if rule:
                rule.begin((key['model_hash'], key['step'], tuple(weights)), scale)
            if bad:
                q[4, 0] = 32
            accepted = tuple(i for i in members if np.abs(q[i-1]).max() <= 31)
            md.verify(accepted == FOUR, 'Unexpected plaintext admission')
            action = rule.decide(accepted) if rule else 'release'
            value = weights[:4] @ q[:4] if action == 'release' else None
        else:
            from research.pf_g1.serial import pf_g1
            # PF-G1 indexes the global roster. Unused rows never enter a retry.
            fx = dict(q=q.tolist() + [[0] * q.shape[1] for _ in ALL[len(members):]],
                      w=weights.tolist(), model_hash=key['model_hash'],
                      round=key['step'], scale=int(scale))
            with pf_g1.pairing_guard():
                value, stats = pf_g1.run(fx, signers, invalid=bad, review=rule)
            action = rule.state if rule else 'release'
            md.verify(stats['admitted'] == text(FOUR) and stats['mass'] == int(weights[:4].sum()),
                      'Unexpected encrypted admission')
            if action == 'retry':
                md.verify(stats['outcome'] == 'retry' and value is None and
                          stats['sent'] == stats['valid'] == stats['key_rows'] == 0, 'Early release')
            else:
                md.verify(stats['outcome'] == 'ok' and stats['sent'] == stats['valid'] == 4
                          and stats['key_rows'] == 2, 'Incomplete release')
            attempts.append(dict(**key, attempt=no, members=text(members), scale=scale, **stats))
        if action == 'release':
            return np.asarray(value), scale, no - 1, attempts
        md.verify(no == 1 and action == 'retry' and value is None, 'Unexpected abort or extra retry')
    raise ValueError('Unterminated attempt')


def train(job):
    ds, seed, rounds, mode = job
    sites, head0, state0, w = init(ds, 'non_iid', seed)
    warm, candidates = model.local_updates(sites, head0, state0)
    head0, state0, valid = fixed31.apply_personal(head0, state0, candidates, w,
                                                   fixed31.encode_round(warm))
    md.verify(valid.all(), 'Warm-up requires all five clients')
    logs, scores, attempts = [], [], []
    # Balance timing order over consecutive seeds.
    offset = (seed - 101) % len(ARMS)
    for arm in ARMS[offset:] + ARMS[:offset]:
        base = dict(dataset=ds, seed=seed, arm=arm)
        head, state = head0.copy(), list(state0)
        signers = None
        if mode == 'encrypted':
            from research.pf_g1.serial import pf_g1
            signers = pf_g1.identities()
        completed = 0
        for step in range(2, rounds + 1):
            delta, candidates = model.local_updates(sites, head, state)
            delta.setflags(write=False)
            key = dict(**base, step=step, model_hash=digest(head), input_hash=digest(delta))
            if any(fixed31.first_fit(row) == fixed31.NO_FIT for row in delta):
                break
            batch = (fixed31.encode_round(delta, mode='fixed', scale=128) if arm == 'fixed128'
                     else fixed31.encode_round(delta))
            if not batch.accepted().all():
                break  # Do not clip or silently switch an infeasible policy.
            oracle, ref, mass = reference(delta[:4], w[:4])
            z, scale, retry, records = aggregate(key, delta, w, batch, signers)
            attempts.extend(records)
            md.verify(scale == (oracle if arm == 'review' else batch.scale) and
                      retry == int(arm == 'review' and oracle > batch.scale), 'Policy mismatch')
            expected = (ref if scale == oracle else
                        w[:4] @ fixed31.encode(delta[:4], scale))
            md.verify(np.array_equal(z, expected), 'Weighted integer sum mismatch')
            truth = np.average(delta[:4], weights=w[:4], axis=0)
            matched = (replay(delta, w, truth, batch.scale, oracle) if arm == 'review'
                       else {a + '_mae': '' for a in ARMS})
            logs.append(dict(**key, weights=text(w), reports=text(batch.reports),
                             initial=batch.scale, final=scale, oracle=oracle, retry=retry,
                             mass=mass, numerator=text(z), aggregate_mae=error(z, mass, scale, truth),
                             **matched))
            head = head + (z / (mass * scale)).reshape(head.shape)
            state = list(candidates[:4]) + state[4:]
            completed += 1
        done = completed == rounds - 1
        metrics = model.evaluate(sites[:4], head, state[:4]) if done else {}
        scores.append(dict(**base, status='ok' if done else 'infeasible', completed=completed,
                           accuracy_4_pct=100 * metrics['accuracy'] if done else '',
                           macro_f1_4_pct=100 * metrics['macro_f1'] if done else ''))
    return logs, scores, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=list(md.SETS), default=list(md.SETS))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(101, 131)))
    parser.add_argument('--rounds', type=int, default=50, help='Includes the common plaintext warm-up')
    parser.add_argument('--mode', choices=('plain', 'encrypted'), default='plain')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--out', type=Path)
    a = parser.parse_args()
    if (min(a.seeds) < 0 or a.rounds < 2 or a.workers < 1 or
            any(len(v) != len(set(v)) for v in (a.datasets, a.seeds))):
        parser.error('Use unique datasets and seeds, nonnegative seeds, positive workers and >=2 rounds')
    out = a.out or RUNS / ('pf-ablation-' + a.mode)
    for ds in a.datasets:
        md.ensure_file(ds)
    packages = ['numpy', 'scipy', 'scikit-learn']
    if a.mode == 'encrypted':
        packages += ['pyblst', 'py-ecc', 'cryptography']
    cfg = dict(vars(a), policy='pf-g1-ablation-v1', scales=fixed31.SCALES, fixed=128,
               arms=ARMS, limit=31, minimum=4, target=5, split='non_iid', alpha=.5,
               warmup='plain', bad_client=5, attack_start=2, direction_verification=False,
               fault='overflow_32' if a.mode == 'plain' else 'invalid_proof',
               evaluation='validation clients 1-4', python=platform.python_version(),
               versions={p: version(p) for p in packages},
               input_sha256={d: md.SETS[d][2] for d in a.datasets})
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2, default=str), encoding='utf-8')
    jobs = [(d, s, a.rounds, a.mode) for d in a.datasets for s in a.seeds]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, (job, records) in enumerate(zip(jobs, pool.map(train, jobs), strict=True), 1):
            ds, seed = job[:2]
            dest = out / ds / str(seed)
            dest.mkdir(parents=True)
            for name, rows in zip(('rounds', 'runs', 'attempts'), records, strict=True):
                save(dest, name + '.csv', rows)
            print(i, '/', len(jobs), ds, seed, flush=True)
    (out / 'FINISHED.txt').write_text('complete\n', encoding='utf-8')
    print('Saved', out)


if __name__ == '__main__':
    main()
