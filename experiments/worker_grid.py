"""Benchmark verification concurrency on full, independently partitioned training rounds."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys

from fedfe.analysis.scaling import batch_id, scenarios, workload, write_csv
from fedfe.analysis.worker_grid import DIM, finalize


def run(folder, cfg, cases):
    from experiments import multiclient, scaling
    import py_ecc

    cfg.update(python=platform.python_version(), py_ecc=py_ecc.__version__,
               platform=sys.platform, logical_cpus=os.cpu_count())
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    batches, fingerprints, inputs = {}, {}, []

    def remember(n, tag, jobs):
        if not jobs or tuple(public.client for public, _, _ in jobs) != tuple(range(1, n + 1)):
            raise RuntimeError("Unexpected training roster")
        digests = []
        for public, cipher, proof in jobs:
            if (public.d, public.mode, public.width) != (DIM, cfg["mode"], cfg["width"]):
                raise RuntimeError("Different verification settings in training")
            digest = sha256(cipher + proof).hexdigest()
            digests.append(digest)
            inputs.append(dict(clients=n, session_tag=tag, client=public.client, dimension=DIM,
                               ciphertext_B=len(cipher), proof_B=len(proof), sha256=digest))
        batches[n, DIM] = jobs
        fingerprints[n, DIM] = batch_id(digests)
        return fingerprints[n, DIM]

    args = argparse.Namespace(out=folder / "training", clients=cfg["clients"], directory="compact",
                              admission="batch", dataset="BreastMNIST", cases=["drop20"],
                              reference_rounds=1, seed=101, verify_workers=4, timeout_ms=2000)
    multiclient.run(args, on_batch=remember)
    write_csv(folder / "inputs.csv", inputs)
    scaling.measure(folder, cfg, cases, batches, fingerprints, multiclient.session.bp)
    finalize(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New output directory")
    action.add_argument("--plan", action="store_true", help="Count inputs and timed checks only")
    parser.add_argument("--clients", type=int, nargs="+", choices=(5, 10, 20), default=[5, 10, 20])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--order-seed", type=int, default=101)
    args = parser.parse_args()
    try:
        cases = scenarios(args.workers, args.clients, [DIM], grid=True)
    except ValueError as exc:
        parser.error(str(exc))
    if args.repeat < 1 or (args.out is not None and args.out.exists()):
        parser.error("Use a positive repeat count and a new directory")
    if args.plan:
        counts = workload(cases, args.repeat)
        counts.update(inputs=sum(args.clients), training_rounds=len(args.clients))
        print(json.dumps(counts, indent=2))
        return
    cfg = dict(workers=args.workers, clients=args.clients, dimension=DIM, repeat=args.repeat,
               order_seed=args.order_seed, mode="joint", width=32, limit=31, warmup_dimensions=1)
    run(args.out, cfg, cases)
