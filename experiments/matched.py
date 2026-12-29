"""Single-process aggregation on the six public fixtures, plus paired proof interoperability."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter, process_time

from experiments.protocols import FIXTURES, fixtures, digest, prepare
from fedfe.analysis.analyse import check
from fedfe.analysis.convergence import DATASETS
from fedfe.analysis.scaling import write_csv


def proof_pair(ds):
    from fedfe.crypto import block_proof as ref, native_proof as fast

    fx = fixtures()[ds]
    x = fx["q"][0]
    pub, secret = ref.new_example(len(x))
    engines = {"py_ecc": ref, "pyblst": fast}
    order = list(engines)
    if DATASETS.index(ds) % 2:
        order.reverse()
    # Both sides use the same test statement and inputs. Random proof coins are independent.
    packets, rows = {}, []
    for name in order:
        start, cpu = perf_counter(), process_time()
        packet = engines[name].prove(pub, secret, x)
        wall, cost = perf_counter()-start, process_time()-cpu
        packets[name] = packet
        rows.append(dict(dataset=ds, dim=len(x), producer=name, generation_ms=wall*1000,
                         generation_cpu_ms=cost*1000, ciphertext_B=len(packet[0]), proof_B=len(packet[1]),
                         ciphertext_sha256=sha256(packet[0]).hexdigest(),
                         proof_sha256=sha256(packet[1]).hexdigest()))
    check(packets["py_ecc"][0] == packets["pyblst"][0], "Different ciphertexts")
    for row in rows:
        for name in order:
            start, cpu = perf_counter(), process_time()
            ok = engines[name].verify(pub, *packets[row["producer"]])
            wall, cost = perf_counter()-start, process_time()-cpu
            check(ok is True, "Cross-verification failed")
            row[name+"_ms"] = wall*1000
            row[name+"_cpu_ms"] = cost*1000
            row[name+"_accepted"] = ok
        order.reverse()
    return rows


def run_proofs(out, workers):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(proof_pair, ds) for ds in reversed(DATASETS)]
        for job in as_completed(jobs):
            pair = job.result()
            rows.extend(pair)
            write_csv(out / "proofs.csv", sorted(rows, key=lambda r: DATASETS.index(r["dataset"])))
            print("Cross-verified", pair[0]["dataset"], flush=True)


def fedfe_trial(fx):
    """One honest, all-online call to the normal single-process FedFE training protocol."""
    from contextlib import redirect_stdout
    from io import StringIO
    from fedfe.crypto import native_proof, protocol as p
    from fedfe.crypto.verification import verification_pool

    p.DIM, p.SCALE = fx["dim"], fx["scale"]
    p.W.clear()
    p.W.update(enumerate(fx["w"], 1))
    # A public dummy parent binds the single round. Only the actual quantized update is compared.
    theta = p.np.zeros((p.DIM, 1), dtype=p.np.float64)
    inputs = dict(enumerate(fx["q"], 1))
    stores = {i: p.LocalSlots(i) for i in p.U}
    timing = {}
    with verification_pool(native_proof, 1) as verifier, redirect_stdout(StringIO()):
        start, cpu = perf_counter(), process_time()
        for slot in stores.values():
            slot.fill(_REGISTRATION[2])
        report, accepted, times = p.secure_round(
            theta, inputs, _REGISTRATION, _GT, stores, None, 1, False,
            scale=p.SCALE, previous_scale=None, verifier=verifier, proof_module=native_proof, timing=timing)
    check(accepted == p.U and report is not None, "Incomplete roster")
    values, _, _, info = report
    check(info["weight_sum"] == sum(fx["w"]) and info["key_rows_verified"] == 2
          and info["proof_checked_ids"] == info["proof_accepted_ids"] == "1 2 3 4 5", "Admission mismatch")
    fields = dict(wall_ms=1000*(timing["sum_ready"]-start), cpu_ms=1000*(timing["sum_ready_cpu"]-cpu),
                  generation_ms=timing["generation_s"]*1000, verification_ms=info["proof_verification_ms"],
                  decrypt_ms=times["解密与有界解码"]*1000, key_checks=info["key_rows_verified"],
                  accepted=info["proof_accepted_ids"], proof_B=5*info["block_bytes_one"])
    return tuple(values.tolist()), 5*info["ct_bytes_one"], fields


_SETUP = _REGISTRATION = _GT = None


def initialize(setup):
    from fedfe.crypto import protocol as p, sum_bench, native_proof

    global _SETUP, _REGISTRATION, _GT
    _SETUP = setup
    system, _GT = p.setup_system()
    _REGISTRATION = p.register_clients(system)
    # Warm imports and the relevant operations with short independent public vectors.
    pub, key = p.bp.new_example(1)
    check(native_proof.verify(pub, *native_proof.prove(pub, key, [0])), "Warmup failed")
    fx = fixtures()["BreastMNIST"]
    for mode in INTEGER_MODES:
        if mode != "FedFE":
            sum_bench.measure(mode, prepare(fx["q"], fx["w"]), fx["w"], setup)


INTEGER_MODES = ("FedFE", "NoEnc", "Masking", "BatchCrypt-packed", "Lepcat-packed", "DCR-MCFE-reference")


def run_pair(job):
    from fedfe.crypto.sum_bench import aggregate

    ds, trial = job
    fx = fixtures()[ds]
    weights = fx["w"]
    expected = tuple(sum(v*w for w, v in zip(weights, col, strict=True))
                     for col in zip(*fx["q"], strict=True))
    modes = list(INTEGER_MODES)
    Random(f"matched/{ds}/{trial}").shuffle(modes)
    records = []
    for i, mode in enumerate(modes, 1):
        if mode == "FedFE":
            actual, length, stats = fedfe_trial(fx)
        else:
            start, cpu = perf_counter(), process_time()
            vectors = prepare(fx["q"], weights)
            actual, length = aggregate(mode, vectors, weights, _SETUP)
            elapsed, used = perf_counter()-start, process_time()-cpu
            stats = dict(wall_ms=1000*elapsed, cpu_ms=1000*used, generation_ms="", verification_ms="",
                         decrypt_ms="", key_checks="", accepted="", proof_B="")
        check(actual == expected, f"{mode} returned a different integer sum")
        records.append(dict(dataset=ds, trial=trial, position=i, mode=mode, dim=len(expected),
                            clients=len(weights), weight=sum(weights), sum_sha256=digest(actual),
                            vector_B=length, **stats))
    return records


def run_sums(out, workers):
    from fedfe.crypto.sum_bench import parameters

    out.mkdir(parents=True, exist_ok=False)
    setup = parameters()
    rows = []
    jobs = [(ds, i) for i in (1, 2, 3) for ds in DATASETS]
    Random(101).shuffle(jobs)
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(setup,)) as pool:
        pending = [pool.submit(run_pair, job) for job in jobs]
        for f in as_completed(pending):
            group = f.result()
            rows.extend(group)
            write_csv(out / "sums.csv", sorted(rows, key=lambda r: (
                DATASETS.index(r["dataset"]), r["trial"], r["position"])))
            print("Verified", group[0]["dataset"], group[0]["trial"], len(rows), flush=True)


def tls_plan():
    for ds, repeats in (("BreastMNIST", 3), ("MNIST", 1)):
        for trial in range(1, repeats+1):
            order = ("py_ecc", "pyblst")
            if ds == "MNIST" or trial == 2:
                order = order[::-1]
            for engine in order:
                yield ds, trial, engine


def run_tls(out):
    from fedfe.crypto.verification import verification_pool
    from fedfe.recovery import session

    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for order, (ds, trial, engine) in enumerate(tls_plan(), 1):
        # Both paths start a fresh verifier pool and client processes per observation.
        with verification_pool(session.proof_engine(engine), 5) as verifier:
            with session.transport(1, proof_backend=engine) as network:
                r = session.trial(*network, ds, "all5", True, trial, order, 250, verifier)
        rows.append(dict(engine=engine, **r))
        write_csv(out / "raw.csv", rows)
        print(ds, trial, engine, r["outcome"], round(r["session_ms"], 2), flush=True)


def configure(out, workers):
    from importlib.metadata import version
    from platform import platform, python_version
    from fedfe.sources import SOURCE, ROOT, CRYPTO, prepare as verify_sources

    check(SOURCE == ROOT and 1 <= workers <= 8, "Use the bundled backend and 1 to 8 workers")
    verify_sources(CRYPTO)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(fixture_sha256=sha256(FIXTURES.read_bytes()).hexdigest(),
               workers=workers, clients=5, block_width=32, integer_range=[-31, 31],
               local_repeats=3, proof_client=1, tls_verify_workers=5,
               platform=platform(), python=python_version(),
               versions={s: version(s) for s in ("pyblst", "py-ecc", "cryptography", "msgpack",
                                                  "gmpy2", "phe", "pycryptodome", "PyNaCl")})
    with (out / "config.json").open("x", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def run_recovery(out):
    from fedfe.recovery import session

    args = argparse.Namespace(full=True, out=out, datasets=["BreastMNIST"], cases=["off2_gap1"],
                              warmup=0, repeat=1, timeout_ms=250, order_seed=101, proof_backend="pyblst",
                              verify_workers=2)
    session.run(args)


def run_training(out):
    from experiments import multiclient

    args = argparse.Namespace(out=out, clients=[5], admission="batch", directory="full", dataset="BreastMNIST",
                              cases=["all_on", "drop20"], reference_rounds=50, seed=101,
                              proof_backend="pyblst", verify_workers=4, timeout_ms=2000)
    multiclient.run(args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4, help="Processes per local study")
    p.add_argument("--with-training", action="store_true", help="Also exercise two live BreastMNIST updates")
    args = p.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    configure(args.out, args.workers)
    run_proofs(args.out / "proof", args.workers)
    run_sums(args.out / "local", args.workers)
    run_tls(args.out / "tls")
    run_recovery(args.out / "recovery")
    if args.with_training:
        run_training(args.out / "training")
