"""Single-machine, second-model-step encrypted regression fixtures for scale review."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from fedfe.core.backend import init, md, model, np
from fedfe.core.output_data import save
from fedfe.crypto.verification import verification_pool
from fedfe.paths import RUNS
from fedfe.range_check.fixed31 import encode, encode_round, apply_personal
from fedfe.range_check.review import ScaleReview
from fedfe.sources import crypto_modules

# The first seed from 101 on with a step-2 change for each affected task.
# VesselMNIST3D is a no-change control. The last fixture fails in the retry.
FIXTURES = {
    'breast': ('BreastMNIST', 104, False),
    'pneumonia': ('PneumoniaMNIST', 105, False),
    'vessel': ('VesselMNIST3D', 101, False),
    'retry_failure': ('BreastMNIST', 104, True),
}


def session(name, workers, proof_backend="py_ecc"):
    from fedfe.recovery.session import proof_engine
    p, _ = crypto_modules()
    bp = proof_engine(proof_backend)
    ds, seed, fail_retry = FIXTURES[name]
    sites, head, state, w = init(ds, 'non_iid', seed)
    d, local = model.local_updates(sites, head, state)
    head, state, ok = apply_personal(head, state, local, w, encode_round(d))
    md.verify(ok.all(), 'Warm-up failed')
    start_head = head.copy()
    delta, _ = model.local_updates(sites, head, state)
    delta.setflags(write=False)
    provisional = encode_round(delta, proof=True)
    md.verify(provisional.accepted().all() and provisional.limit == p.H == -p.L == 31, 'Range settings')
    review = ScaleReview(provisional.reports)
    p.DIM = head.size
    p.W.clear()
    p.W.update({i:int(w[i-1]) for i in p.U})
    system, gt = p.setup_system()
    reg = p.register_clients(system)
    stores = {i:p.LocalSlots(i) for i in p.U}
    rows, coords = [], []
    ids = lambda xs: ' '.join(map(str, xs))
    with verification_pool(bp, workers) as verifier:
        for attempt in (1, 2):
            begin = perf_counter()
            members, scale = review.members, review.scale
            for i in members:
                stores[i].fill(reg[2])
            # Re-encode the original local values, never the decoded first upload.
            updates = {i:encode(delta[i-1], scale).tolist() for i in members}
            bad = (5,) if attempt == 1 else ((4,) if fail_retry else ())
            trace = {}
            output, accepted, _ = p.secure_round(
                head, updates, reg, gt, stores, None, 1, False,
                scale=scale, previous_scale=None, verifier=verifier, proof_module=bp,
                test_invalid_proofs=bad,
                test_trace=trace, scale_review=review)
            elapsed = perf_counter()-begin
            expected = tuple(i for i in members if i not in bad)
            md.verify(tuple(trace['checked']) == tuple(trace['uploads']) == members and
                      accepted == expected and np.array_equal(head, start_head), 'Invalid state or list')
            md.verify(all(len(stores[i].spent) == (1 if i == 5 else attempt) for i in p.U),
                      'Fresh secrets not consumed as expected')
            row = dict(fixture=name, dataset=ds, seed=seed, attempt=attempt, scale=scale,
                       reports=ids(provisional.reports), roster=ids(members), invalid=ids(bad),
                       accepted=ids(accepted), responders=ids(trace['responses']), action=review.state,
                       session=trace['session'], previous=trace['previous'], evidence=trace['evidence'],
                       uploads=len(trace['uploads']), ciphertext_proof_bytes=trace['ciphertext_proof_bytes'],
                       sealed_share_bytes=trace['sealed_share_bytes'], local_seconds=elapsed,
                       weights=ids(w), mass=0, verified_rows=0, coordinates=0, receipt='')
            rows.append(row)
            if output is None:
                md.verify(not trace['responses'] and review.state in ('retry','abort'), 'Premature response')
                if review.state == 'retry':
                    md.verify(attempt == 1 and review.scale > scale and review.members == (1,2,3,4),
                              'Invalid second attempt')
                    continue
                md.verify(fail_retry and attempt==2, 'Unexpected abort')
                break
            md.verify(not fail_retry and review.state=='release' and trace['responses']==[1,2,3,4], 'Bad release')
            z, new, _, info = output
            ref = encode_round(delta[:4], proof=True)
            mass = int(w[:4].sum())
            clear = w[:4] @ ref.values
            md.verify(ref.scale == scale and info['weight_sum']==mass and np.array_equal(z,clear)
                      and np.array_equal(new, head+(clear/(scale*mass)).reshape(head.shape))
                      and info['key_rows_verified']==2, 'Four-client result mismatch')
            row.update(mass=mass, verified_rows=2, coordinates=len(z), receipt=info['commit_digest'])
            coords = [dict(fixture=name,coordinate=j+1,reference=int(x),decrypted=int(z[j]))
                      for j,x in enumerate(clear)]
            break
    md.verify(review.state == ('abort' if fail_retry else 'release'), 'Round did not terminate')
    return rows, coords


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fixtures', choices=list(FIXTURES), nargs='+', default=list(FIXTURES))
    ap.add_argument('--proof-backend', choices=('py_ecc','pyblst'), default='py_ecc')
    ap.add_argument('--workers', type=int, choices=range(1,6), default=1)
    ap.add_argument('--out', type=Path, default=RUNS/'review_crypto')
    a = ap.parse_args()
    if len(set(a.fixtures)) != len(a.fixtures):
        ap.error('Duplicate fixture')
    for name in a.fixtures:
        md.ensure_file(FIXTURES[name][0])
    a.out.mkdir(parents=True,exist_ok=False)
    cfg = dict(fixtures=a.fixtures,workers=a.workers,proof_backend=a.proof_backend,plaintext_warmup=1,encrypted_model_step=2,
               policy='review-v1',direction_verification=False)
    (a.out/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    logs, coordinates = [], []
    for name in a.fixtures:
        print('Start', name, flush=True)
        rows, parts = session(name, a.workers, a.proof_backend)
        logs.extend(rows)
        coordinates.extend(parts)
        save(a.out,'attempts.csv',logs)
        save(a.out,'coordinates.csv',coordinates)
        print('PASS',name,[(r['scale'],r['action']) for r in rows], flush=True)
    (a.out/'FINISHED.txt').write_text('complete\n', encoding='utf-8')


if __name__ == '__main__':
    main()
