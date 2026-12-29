"""PF-FedFE research harness for public data. Each arm uses a separate output directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import platform
from random import Random
from time import perf_counter_ns, process_time_ns

from experiments.protocols import FIXTURES, digest, fixtures
from fedfe.analysis.analyse import check
from fedfe.analysis.convergence import DATASETS
from fedfe.analysis.scaling import write_csv

CASES = ("online", "off1", "off2", "repair", "stop")
TRIALS = 3
WORKERS = 3
_MODULUS = None


def plan():
    jobs = [(ds, t) for t in range(1, TRIALS+1) for ds in DATASETS]
    Random(101).shuffle(jobs)
    return jobs


def expected(fx):
    return tuple(sum(w*x for w, x in zip(fx["w"], col, strict=True))
                 for col in zip(*fx["q"], strict=True))


def init_reference():
    """Only the reference workers import the pairing-based FedFE implementation."""
    from experiments import matched
    from fedfe.crypto import native_proof, protocol as p
    system, matched._GT = p.setup_system()
    matched._REGISTRATION = p.register_clients(system)
    pub, key = p.bp.new_example(1)
    check(native_proof.verify(pub, *native_proof.prove(pub, key, [0])), "Warmup failed")


def reference(job):
    from experiments.matched import fedfe_trial

    ds, t = job
    fx = fixtures()[ds]
    result, size, times = fedfe_trial(fx)
    check(result == expected(fx), "Reference output mismatch")
    return [dict(dataset=ds, trial=t, dim=fx["dim"], weight=sum(fx["w"]), sum_sha256=digest(result),
                 vector_B=size, **times)]


def run_grid(root, init, fn, initargs=()):
    groups = {}
    jobs = plan()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init, initargs=initargs) as pool:
        pending = {pool.submit(fn, job): job for job in jobs}
        for future in as_completed(pending):
            job = pending[future]
            groups[job] = future.result()
            write_csv(root / "raw.csv", [r for k in jobs if k in groups for r in groups[k]])
            print(len(groups), "/", len(jobs), *job, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("reference", "candidate", "training"))
    p.add_argument("--out", type=Path, required=True, help="New directory for this arm")
    args = p.parse_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    libraries = ["cryptography", "numpy"]
    if args.arm == "reference":
        libraries.extend(["py-ecc", "pyblst"])
    else:
        libraries.extend(["gmpy2", "pycryptodome", "phe"])
    config = dict(arm=args.arm, clients=5, seed=101, python=platform.python_version(),
                  platform=platform.platform(), versions={lib: version(lib) for lib in libraries},
                  fixture_sha256=sha256(FIXTURES.read_bytes()).hexdigest(),
                  workers=1 if args.arm == "training" else WORKERS, transport="in_process")
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    (root/"config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    if args.arm == "reference":
        run_grid(root, init_reference, reference)
    elif args.arm == "candidate":
        run_candidate(root)
    else:
        run_training(root)
    (root/"finished.txt").write_text("Complete\n", encoding="utf-8")


def no_pairing_imports():
    import sys
    check(not any(k in sys.modules for k in ("py_ecc", "pyblst", "fedfe.crypto.protocol")),
          "Run this arm in a fresh interpreter without a pairing backend")


def order(ds, trial):
    cases = ["Lepcat-packed", *CASES]
    Random(f"pf/v1/{ds}/{trial}").shuffle(cases)
    return cases


def rotation(ds, trial):
    return DATASETS.index(ds)+trial-1


def call_pf(fx, n, case, offset):
    from fedfe.crypto.pf_fedfe import aggregate

    start, cpu = perf_counter_ns(), process_time_ns()
    result, counts = aggregate(fx["q"], fx["w"], n, model=fx["model_hash"], step=fx["round"],
                               scale=fx["scale"], case=case, rotation=offset)
    counts.update(wall_ns=perf_counter_ns()-start, cpu_ns=process_time_ns()-cpu)
    check((case == "stop") == (result is None), "Incorrect threshold outcome")
    if result is not None:
        check(result == expected(fx), "Wrong recovered sum")
    return result, counts


def init_candidate(n):
    global _MODULUS
    _MODULUS = n
    from fedfe.crypto import sum_bench
    from experiments.protocols import prepare
    fx = fixtures()["BreastMNIST"]
    call_pf(fx, n, "repair", 0)
    value, _ = sum_bench.dcr(prepare(fx["q"], fx["w"]), fx["w"], n, True)
    check(value == expected(fx), "Warmup mismatch")
    no_pairing_imports()


def candidate(job):
    from experiments.protocols import prepare
    from fedfe.crypto import sum_bench
    ds, trial = job
    fx = fixtures()[ds]
    rows = []
    for pos, case in enumerate(order(ds, trial), 1):
        if case == "Lepcat-packed":
            start, cpu = perf_counter_ns(), process_time_ns()
            value, size = sum_bench.dcr(prepare(fx["q"], fx["w"]), fx["w"], _MODULUS, True)
            counts = dict(wall_ns=perf_counter_ns()-start, cpu_ns=process_time_ns()-cpu, vector_B=size,
                          tag="", live="", responses="", recovered_seeds="", resends="", response_B="",
                          recovery_ns="")
            check(value == expected(fx), "Control mismatch")
        else:
            value, counts = call_pf(fx, _MODULUS, case, rotation(ds, trial))
        rows.append(dict(dataset=ds, trial=trial, position=pos, case=case, dim=fx["dim"], scale=fx["scale"],
                         weight=sum(fx["w"]), outcome="stop" if value is None else "ok",
                         coordinates=0 if value is None else len(value),
                         sum_sha256="" if value is None else digest(value),
                         max_abs_error="" if value is None else max(abs(a-b) for a, b in
                             zip(value, expected(fx), strict=True)), **counts))
    no_pairing_imports()
    return rows


def run_candidate(root):
    from fedfe.crypto.sum_bench import parameters
    run_grid(root, init_candidate, candidate, (parameters()[0],))


def training_trace(n=None):
    """Feed the actual PF sum to the next iteration. n=None independently replays in plaintext."""
    import numpy as np
    from fedfe.core import model
    from fedfe.datasets import meddata
    from fedfe.range_check import fixed31

    def fingerprint(head):
        return sha256(head.astype(">f8").tobytes()).hexdigest()

    sites = meddata.make_data("BreastMNIST", "iid", 101)
    head, private = meddata.binary_init(sites, "BreastMNIST", 101)
    weights = [len(y) for _, y, _, _ in sites]
    for t in range(1, 51):
        before = fingerprint(head)
        changes, candidates = model.local_updates(sites, head, private)
        batch = fixed31.encode_round(changes)
        check(batch.accepted().all() and batch.clipped == 0 and batch.limit == 31, "Encoding rejected")
        case = CASES[(t-1) % 4]
        fx = dict(model_hash=before, round=t, w=weights, q=batch.values.tolist(), scale=batch.scale)
        if n is None:
            value, stats = expected(fx), {}
            head, private, _ = fixed31.apply_personal(head, private, candidates, np.array(weights), batch)
        else:
            value, stats = call_pf(fx, n, case, t-1)
            head = head + (np.asarray(value)/(sum(weights)*batch.scale)).reshape(head.shape)
            private = candidates
        yield dict(step=t, case=case, before=before, after=fingerprint(head), weight=sum(weights),
                   scale=batch.scale, peak=batch.raw_peak, clipped=batch.clipped, sum_sha256=digest(value),
                   **model.evaluate(sites, head, private), **stats)


def run_training(root):
    from fedfe.crypto.sum_bench import parameters
    rows = []
    for row in training_trace(parameters()[0]):
        no_pairing_imports()
        rows.append(row)
        write_csv(root / "raw.csv", rows)
        if len(rows) % 10 == 0:
            print(len(rows), "training updates complete", flush=True)
