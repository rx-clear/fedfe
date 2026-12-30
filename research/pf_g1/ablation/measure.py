"""Encrypted PF-G1 measurements on matched, public round-two inputs."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns

from common import HERE, ROOT, ARMS, DATASETS, require, save, fingerprint
sys.path[:0] = [str(ROOT), str(HERE.parent / "parallel")]
from fedfe.core.backend import init, model, np
from fedfe.range_check import fixed31
from fedfe.range_check.review import ScaleReview
from experiments.review import reference
from pf_parallel import run, pairing_guard, identities
from pf_workers import Workers


def fixture(ds, seed):
    sites, head, state, weights = init(ds, "non_iid", seed)
    delta, candidates = model.local_updates(sites, head, state)
    head, state, valid = fixed31.apply_personal(
        head, state, candidates, weights, fixed31.encode_round(delta, proof=True))
    require(valid.all(), "warm-up round rejected")
    delta, _ = model.local_updates(sites, head, state)
    delta.setflags(write=False)
    return delta, weights, fingerprint(head)


def measure(data, arm, pool, keys):
    delta, weights, head = data
    initial = fixed31.encode_round(delta, proof=True)
    require(initial.accepted().all(), "unexpected exclusion")
    optimum, _, mass = reference(delta[:4], weights[:4])
    expected = {"fixed64": 64, "dynamic": initial.scale, "review": optimum}[arm]
    target = tuple(map(int, weights[:4] @ fixed31.encode(delta[:4], expected)))
    context = dict(round=2, model_hash=head, w=weights.tolist())
    records = []
    review = None
    for index in (1, 2):
        t0 = perf_counter_ns()
        if index == 1:
            if arm == "fixed64":
                scale = 64
            else:
                reports = tuple(fixed31.first_fit(x) for x in delta)
                scale = fixed31.SCALES[max(reports)-1]
                if arm == "review":
                    review = ScaleReview(reports)
            members = (1, 2, 3, 4, 5)
        else:
            scale, members = review.scale, review.members
        rows = [fixed31.encode(x, scale).tolist() if i in members else [0]*len(x)
                for i, x in enumerate(delta, 1)]
        fx = dict(**context, q=rows, scale=scale)
        with pairing_guard():
            value, stats = run(fx, keys, invalid=(5,) if index == 1 else (),
                               review=review, workers=pool, schedule="both")
        elapsed = (perf_counter_ns() - t0)/1e6
        require(stats["admitted"] == "1 2 3 4" and stats["mass"] == mass, "wrong roster")
        fields = ("session", "outcome", "admitted", "mass", "sent", "valid", "key_rows",
                  "vector_B", "proof_B", "sealed_B", "prove_ms", "verify_ms", "wall_ms")
        row = {name: stats[name] for name in fields}
        row.update(attempt=index, scale=scale, elapsed_ms=elapsed, sum_sha256="")
        records.append(row)
        if stats["outcome"] == "retry":
            require(index == 1 and arm == "review" and value is None and
                    stats["sent"] == stats["key_rows"] == 0, "premature response")
            continue
        require(stats["outcome"] == "ok" and scale == expected and value == target and
                stats["valid"] == 4 and stats["key_rows"] == 2, "wrong release")
        row["sum_sha256"] = sha256(np.asarray(value, dtype="<i4").tobytes()).hexdigest()
        require(index == 1 + (arm == "review" and optimum > initial.scale), "wrong attempts")
        return records
    raise ValueError("no final result")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rng = Random(101)
    tasks = list(product(DATASETS, range(101, 106)))
    cases = {k: fixture(*k) for k in tasks}
    orders = {k: rng.sample(ARMS, len(ARMS)) for k in tasks}
    keys = identities()
    rows = []
    with Workers() as pool:
        info = dict(python=sys.version.split()[0], cpus=os.cpu_count(),
                    workers=pool.process_count, startup_s=pool.startup_ms/1000,
                    versions={k: version(k) for k in ("numpy", "scipy", "pyblst", "py-ecc", "cryptography")})
        measure(cases["BreastMNIST", 104], "review", pool, keys)
        for rep in (1, 2):
            rng.shuffle(tasks)
            for k in tasks:
                ds, seed = k
                data = cases[k]
                sequence = orders[k] if rep == 1 else orders[k][::-1]
                for pos, arm in enumerate(sequence, 1):
                    for row in measure(data, arm, pool, keys):
                        rows.append(dict(dataset=ds, seed=seed, rep=rep, position=pos, arm=arm,
                                         model=data[2], delta=fingerprint(data[0]), **row))
                print(rep, ds, seed, len(rows), flush=True)
    require(len({r["session"] for r in rows}) == len(rows), "repeated sessions")
    save(args.out/"attempts.csv", rows)
    (args.out/"environment.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
