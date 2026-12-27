"""Benchmark real server-side range proof verification on public update prefixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import sys

from fedfe.analysis.scaling import (
    FIXTURES, batch_id, finalize, fixture, scenarios, schedule, workload, write_csv,
)
from fedfe.crypto.verification import verification_pool


def make_job(item):
    """Build one independent test submission. The ephemeral secret stays local."""
    from fedfe.crypto import block_proof as bp

    client, values = item
    pub, secret = bp.new_example(len(values), width=32, mode="joint")
    pub = replace(pub, client=client)
    cipher, proof = bp.prove(pub, secret, values)
    return pub, cipher, proof


def prepare(cases, vectors, folder):
    batches, fingerprints, rows = {}, {}, []
    # Prefixes of a common batch keep the workload matched across counts and pools.
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context("spawn")) as pool:
        for d in sorted({d for _, _, d in cases}, reverse=True):
            size = max(n for _, n, dim in cases if dim == d)
            tasks = [(i + 1, vectors[i % len(vectors)][:d]) for i in range(size)]
            print(f"Preparing {size} independent submissions with {d} coordinates", flush=True)
            batch = tuple(pool.map(make_job, tasks))
            hashes = []
            for public, cipher, proof in batch:
                digest = sha256(cipher + proof).hexdigest()
                hashes.append(digest)
                rows.append(dict(dimension=d, client=public.client,
                                 fixture_row=(public.client - 1) % len(vectors) + 1,
                                 ciphertext_B=len(cipher), proof_B=len(proof), sha256=digest))
            for n in {n for _, n, dim in cases if dim == d}:
                batches[n, d] = batch[:n]
                fingerprints[n, d] = batch_id(hashes[:n])
    write_csv(folder / "inputs.csv", rows)
    return batches, fingerprints


def run(folder, cfg, cases, vectors):
    from fedfe.crypto import block_proof as bp

    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    batches, fingerprints = prepare(cases, vectors, folder)
    measure(folder, cfg, cases, batches, fingerprints, bp)
    finalize(folder)


def measure(folder, cfg, cases, batches, fingerprints, bp):
    """Time identical public submissions across reusable, prewarmed pools."""
    warmup = [make_job((i + 1, [0])) for i in range(max(cfg["workers"]))]
    rows = []
    with ExitStack() as stack:
        pools = {}
        for w in cfg["workers"]:
            verifier = stack.enter_context(verification_pool(bp, w))
            if verifier.check(warmup[:w]).accepted != tuple(range(1, w + 1)):
                raise RuntimeError("Verification warmup failed")
            pools[w] = verifier
        plan = schedule(cases, cfg["repeat"], cfg["order_seed"])
        for order, (trial, (w, n, d)) in enumerate(plan, 1):
            jobs = batches[n, d]
            result = pools[w].check(jobs)
            expected = tuple(range(1, n + 1))
            if result.checked != expected or result.accepted != expected:
                raise RuntimeError("Unexpected proof decision or roster")
            elapsed = round(result.seconds * 1000, 6)
            rows.append(dict(order=order, trial=trial, workers=w, clients=n, dimension=d,
                             elapsed_ms=elapsed, checked=len(result.checked),
                             accepted=len(result.accepted),
                             ciphertext_B=sum(len(c) for _, c, _ in jobs),
                             proof_B=sum(len(p) for _, _, p in jobs),
                             batch_sha256=fingerprints[n, d]))
            write_csv(folder / "raw.csv", rows)
            print(f"{order}/{len(cases)*cfg['repeat']} trial={trial} workers={w} "
                  f"clients={n} d={d} verified in {elapsed:.2f} ms", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, epilog="First value of each list sets the common case.")
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New output directory")
    action.add_argument("--plan", action="store_true", help="Preview the workload without running proofs")
    ap.add_argument("--dataset", default="MNIST")
    ap.add_argument("--workers", type=int, nargs="+", default=[5, 1, 2, 3, 4])
    ap.add_argument("--clients", type=int, nargs="+", default=[5, 4, 10, 20])
    ap.add_argument("--dimensions", type=int, nargs="+", default=[4, 8, 16, 33])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--order-seed", type=int, default=101)
    ap.add_argument("--grid", action="store_true", help="Measure every combination of the three lists")
    args = ap.parse_args()
    try:
        cases = scenarios(args.workers, args.clients, args.dimensions, args.grid)
        vectors = fixture(args.dataset, args.dimensions)
        if args.repeat < 1:
            raise ValueError("Use at least one repeat")
        if args.out is not None and args.out.exists():
            raise ValueError("Use a new output directory")
    except ValueError as exc:
        ap.error(str(exc))
    if args.plan:
        print(json.dumps(workload(cases, args.repeat), indent=2))
        return
    import py_ecc

    cfg = dict(workers=args.workers, clients=args.clients, dimensions=args.dimensions,
               grid=args.grid, repeat=args.repeat, order_seed=args.order_seed, dataset=args.dataset,
               fixture_sha256=sha256(FIXTURES.read_bytes()).hexdigest(),
               mode="joint", width=32, limit=31, warmup_dimensions=1,
               python=platform.python_version(), py_ecc=py_ecc.__version__,
               platform=sys.platform, logical_cpus=os.cpu_count())
    run(args.out, cfg, cases, vectors)
