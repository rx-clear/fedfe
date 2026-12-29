"""Compare two G1 aggregation backends after successful FedFE verification and recovery."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from experiments.protocols import FIXTURES
from fedfe.analysis.convergence import DATASETS
from fedfe.analysis.scaling import write_csv
from fedfe.crypto.ciphertext_sum import BACKENDS


def plan():
    yield "BreastMNIST", 0, "py_ecc"
    for i, ds in enumerate(DATASETS):
        for backend in (BACKENDS if i % 2 == 0 else BACKENDS[::-1]):
            yield ds, 1, backend


def run(out):
    from importlib.metadata import version
    from platform import platform, python_version
    from fedfe.crypto.verification import verification_pool
    from fedfe.recovery import session

    jobs = list(plan())
    out.mkdir(parents=True, exist_ok=False)
    engine = session.proof_engine("pyblst")
    cfg = dict(proof_backend="pyblst", verify_workers=5, clients=5, threshold=3, quorum=4,
               datasets=list(DATASETS), warmup=1, repeat=1, case="all5", timeout_ms=250,
               transport="TLS1.3/TCP/127.0.0.1", python=python_version(), platform=platform(),
               versions={k: version(k) for k in ("py-ecc", "pyblst", "cryptography", "msgpack")},
               fixture_sha256=sha256(FIXTURES.read_bytes()).hexdigest())
    (out / "config.json").write_text(json.dumps(cfg, indent=2)+"\n", encoding="utf-8")
    rows = []
    with verification_pool(engine, 5) as verifier, session.transport(len(jobs), proof_backend="pyblst") as net:
        for order, (ds, iteration, backend) in enumerate(jobs, 1):
            row = session.trial(*net, ds, "all5", True, iteration, order, 250, verifier,
                                sum_backend=backend, compare_sum=True)
            rows.append(row)
            write_csv(out / "raw.csv", rows)
            print(order, ds, backend, round(row["session_ms"], 1), round(row["ct_sum_ms"], 2),
                  round(row["replay_ct_sum_ms"], 2), row["matched_points"], flush=True)
    (out / "finished.txt").write_text("Complete\n", encoding="utf-8")


def parallel(out):
    """Time the optional server pool separately so serial comparisons stay paired."""
    from fedfe.recovery import session

    args = argparse.Namespace(out=out, full=True, cases=["all5"], datasets=list(DATASETS), repeat=1,
                              warmup=1, timeout_ms=250, order_seed=101, verify_workers=5,
                              proof_backend="pyblst", sum_backend="pyblst", pairing_workers=4)
    session.run(args)


def training(out):
    from experiments import multiclient

    for folder, backend, workers in (("py_ecc", "py_ecc", 1), ("pyblst", "pyblst", 1), ("pool", "pyblst", 4)):
        args = argparse.Namespace(out=out / folder, clients=[5], admission="batch", directory="full",
                                  dataset="BreastMNIST", cases=["all_on", "drop20", "repair"],
                                  reference_rounds=50, seed=101, verify_workers=4, timeout_ms=2000,
                                  proof_backend="pyblst", sum_backend=backend, pairing_workers=workers)
        multiclient.run(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-training", action="store_true",
                        help="Also compare three encrypted BreastMNIST training rounds per implementation")
    args = parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    if args.with_training:
        from fedfe.datasets import meddata
        meddata.ensure_file("BreastMNIST")
    run(args.out)
    if args.with_training:
        training(args.out / "training")
    parallel(args.out / "pool")
