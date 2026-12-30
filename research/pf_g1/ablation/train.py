"""Matched plaintext trajectories, with an input-matched comparison on retry rounds."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

from common import ROOT, ARMS, CASES, DATASETS, SEEDS, ROUNDS, require, save, fingerprint
sys.path.insert(0, str(ROOT))
from experiments.review import evaluate_attempt, reference
from fedfe.core.backend import init, model, np
from fedfe.range_check import fixed31


def errors(delta, weights, scale):
    """Unweighted client-coordinate MAE and MAE of the weighted mean update."""
    residual = np.rint(delta*scale)/scale - delta
    return (float(np.abs(residual).mean()),
            float(np.abs((weights @ residual)/weights.sum()).mean()))


def trajectory(ds, seed, sites, initial, private, weights, case, arm):
    head, state = initial.copy(), list(private)
    start = fingerprint(head)
    base = dict(dataset=ds, seed=seed, case=case)
    path = sha256()
    events = []
    maes = []
    counts = {s: 0 for s in fixed31.SCALES}
    for step in range(1, ROUNDS+1):
        delta, candidates = model.local_updates(sites, head, state)
        delta.setflags(write=False)
        reject = case == "reject5" and step > 1
        n = 4 if reject else 5
        active = tuple(range(1, n+1))
        batch = (fixed31.encode_round(delta, mode="fixed", scale=64, proof=True)
                 if arm == "fixed64" else fixed31.encode_round(delta, proof=True))
        require(batch.accepted().all() and not batch.clipped, f"unencodable {base} {step}")
        scale = batch.scale
        if arm == "review":
            attempts, z, mass = evaluate_attempt(delta, weights, batch.reports, (5,) if reject else ())
            scale = attempts[-1][1]
            require(attempts[-1][2:] == (active, "release"), "unexpected admission/abort")
            require(attempts[0][1] == batch.scale and len(attempts) == 1 + (scale > batch.scale),
                    "unexpected re-encoding")
            oracle, truth, w = reference(delta[:n], weights[:n])
            require(scale == oracle and mass == w and np.array_equal(z, truth), "direct encoding")
            if len(attempts) == 2:
                require(reject and attempts[0][3] == "retry", "unexpected retry")
                before, agg_before = errors(delta[:n], weights[:n], batch.scale)
                after, agg_after = errors(delta[:n], weights[:n], scale)
                require(after <= before + 1e-15, "non-nested rounding")
                events.append(dict(**base, step=step, initial=batch.scale, final=scale,
                                   mae_before=before, mae_after=after,
                                   aggregate_before=agg_before, aggregate_after=agg_after))
            head = head + (z/(mass*scale)).reshape(head.shape)
            state = candidates[:n] + state[n:]
        else:
            if reject:
                batch.values[4, 0] = 32  # same rejection event as experiments/review.py
            head, state, valid = fixed31.apply_personal(head, state, candidates, weights, batch)
            require(tuple(np.flatnonzero(valid)+1) == active, "unexpected admission/abort")
            z = weights[:n] @ batch.values[:n]
        counts[scale] += 1
        maes.append(errors(delta[:n], weights[:n], scale))
        path.update(bytes.fromhex(fingerprint(head)))
        path.update(z.astype(">i8").tobytes())
    # Score the same four participating sites in the rejection scenario.
    k = 4 if case == "reject5" else 5
    scores = model.evaluate(sites[:k], head, state[:k])
    mean_mae, mean_agg = np.mean(maes, axis=0)
    return dict(**base, arm=arm, rounds=len(maes), retries=len(events),
                **{f"s{s}": counts[s] for s in counts}, mae=mean_mae, aggregate_mae=mean_agg,
                accuracy=scores["accuracy"], macro_f1=scores["macro_f1"],
                n_val=sum(len(site[3]) for site in sites[:k]),
                start=start, path=path.hexdigest()), events


def job(args):
    ds, seed = args
    sites, head, state, weights = init(ds, "non_iid", seed)
    return [trajectory(ds, seed, sites, head, state, weights, case, arm)
            for case, arm in product(CASES, ARMS)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    logs, events = [], []
    jobs = list(product(DATASETS, SEEDS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, batch in enumerate(pool.map(job, jobs), 1):
            for result, retry_rounds in batch:
                logs.append(result)
                events.extend(retry_rounds)
            if i % 5 == 0:
                print(f"{i}/{len(jobs)} paired jobs, {len(events)} retries", flush=True)
    save(args.out/"training.csv", logs)
    save(args.out/"retries.csv", events)


if __name__ == "__main__":
    main()
