"""Independent secure sessions starting from the same clean one-step model."""
import argparse
import json
from pathlib import Path

from fedfe.core.backend import init, md, model, np
from fedfe.core.output_data import save
from fedfe.crypto.verification import verification_pool
from fedfe.paths import RUNS
from fedfe.range_check.fixed31 import POLICY_ID, encode_round, apply_personal
from fedfe.sources import crypto_modules


def session(dataset, seed, bad, workers):
    p, bp = crypto_modules()
    sites, head, state, w = init(dataset, 'non_iid', seed)
    # One warm-up model update is plaintext. Start an independent signed session
    # with this checkpoint as its initial model, never a fabricated parent receipt.
    d, local = model.local_updates(sites, head, state)
    head, state, ok = apply_personal(head, state, local, w, encode_round(d))
    md.verify(ok.all(), 'Invalid warm-up')
    delta, _ = model.local_updates(sites, head, state)
    batch = encode_round(delta, proof=True)
    md.verify(batch.accepted().all() and batch.limit == p.H == -p.L == 31, 'Input bounds')
    p.DIM = int(head.size)
    p.W.clear()
    p.W.update({i: int(w[i-1]) for i in p.U})
    system, gt = p.setup_system()
    registration = p.register_clients(system)
    stores = {i: p.LocalSlots(i) for i in p.U}
    for store in stores.values():
        store.fill(registration[2])
    trace = {}
    updates = {i: batch.values[i-1].tolist() for i in p.U}
    before = head.copy()
    with verification_pool(bp, workers) as verifier:
        result, accepted, _ = p.secure_round(
            head, updates, registration, gt, stores, None, 1, False,
            scale=batch.scale, previous_scale=None, verifier=verifier,
            test_invalid_proofs=bad, test_trace=trace)
    expected = tuple(i for i in p.U if i not in bad)
    md.verify(accepted == expected and trace['accepted'] == list(expected), 'Wrong proof decisions')
    md.verify(trace['checked'] == trace['uploads'] == list(p.U), 'Expected exactly one upload per client')
    md.verify(not set(bad).intersection(trace['responses']), 'Rejected client participated')
    md.verify(np.array_equal(head, before), 'Input checkpoint changed')
    as_ids = lambda items: ' '.join(map(str, items))
    meta = dict(dataset=dataset, seed=seed, invalid_ids=as_ids(bad))
    row = dict(**meta, model_step=2, session_round=1, scale=batch.scale, limit=batch.limit,
               sample_weights=as_ids(w), uploads=as_ids(trace['uploads']), checked=as_ids(trace['checked']),
               accepted=as_ids(accepted), responders=as_ids(trace['responses']),
               committed=int(result is not None), key_rows_verified=0, weight_sum=0,
               equal_coordinates=0, max_abs_error='', digest='')
    coords = []
    if len(expected) < 4:
        md.verify(result is None and not trace['responses'], 'Insufficient clients must not release')
    else:
        md.verify(result is not None and trace['responses'] == list(expected), 'Missing result')
        z, new, _, info = result
        mass = sum(int(w[i-1]) for i in expected)
        clear = sum(int(w[i-1]) * batch.values[i-1] for i in expected)
        md.verify(info['weight_sum'] == mass and info['key_rows_verified'] == 2, 'Weight/key mismatch')
        md.verify(not info['offline_after_accept'] and info['retransmits'] == 0, 'Unexpected outage')
        md.verify(np.array_equal(z, clear), 'Encrypted result disagrees with reference')
        md.verify(np.array_equal(new, before + (clear/(mass*batch.scale)).reshape(before.shape)), 'Wrong model')
        row.update(key_rows_verified=info['key_rows_verified'], weight_sum=mass,
                   equal_coordinates=len(z), max_abs_error=int(abs(z-clear).max()), digest=info['commit_digest'])
        for j, value in enumerate(z):
            coords.append(dict(**meta, coordinate=j+1, reference=int(clear[j]), decrypted=int(value),
                               abs_error=int(abs(value-clear[j]))))
    return row, coords


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--datasets', nargs='+', choices=list(md.SETS), default=list(md.SETS))
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--workers', type=int, choices=range(1, 6), default=1)
    ap.add_argument('--cases', type=int, nargs='+', choices=(1, 2), default=[1])
    ap.add_argument('--out', type=Path, default=RUNS/'malicious_crypto')
    a = ap.parse_args()
    if a.seed < 0 or any(len(set(v)) != len(v) for v in (a.datasets, a.cases)):
        ap.error('Use a nonnegative seed and unique tasks and cases')
    for ds in a.datasets:
        md.ensure_file(ds)
    a.out.mkdir(parents=True, exist_ok=False)
    config = dict(vars(a), range_policy=POLICY_ID, direction_verification=False, plaintext_warmup=1)
    (a.out/'config.json').write_text(json.dumps(config, default=str, indent=2), encoding='utf-8')
    rows, coords = [], []
    for count in a.cases:
        for ds in a.datasets:
            print(ds, 'invalid proofs:', count, flush=True)
            rec, parts = session(ds, a.seed, tuple(range(6-count, 6)), a.workers)
            rows.append(rec)
            coords.extend(parts)
            save(a.out, 'sessions.csv', rows)
            save(a.out, 'coordinates.csv', coords)
            print('PASS', ds, rec['accepted'], rec['equal_coordinates'], flush=True)
    (a.out/'FINISHED.txt').write_text(f'{len(rows)} sessions\n', encoding='utf-8')


if __name__ == '__main__':
    main()
