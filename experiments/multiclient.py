"""Full multi-client TLS rounds, followed by a matched plaintext training reference."""
import argparse
import json
import os
from pathlib import Path
import platform
import ssl
from time import perf_counter
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from fedfe.core.output_data import save
from fedfe.crypto.verification import verification_pool
from fedfe.datasets import meddata
from fedfe.recovery import session
from fedfe.recovery.training import LocalTrainer, TrainingRound, reference_trace


class _RetainBatch:
    """Keep one authenticated public batch for a subsequent verification benchmark."""

    def __init__(self, verifier):
        self.verifier = verifier
        self.batch = None

    def check(self, jobs):
        if self.batch is not None:
            raise RuntimeError("Expected exactly one batch per cohort")
        jobs = tuple(jobs)
        result = self.verifier.check(jobs)
        if result.checked == result.accepted:
            self.batch = jobs
        return result


def run_cohort(root, args, n, *, on_batch=None):
    if on_batch is not None and (args.admission != "batch" or len(args.cases) != 1):
        raise ValueError("Capturing inputs requires a single batch round")
    folder = root / str(n)
    folder.mkdir()
    sites = meddata.make_data(args.dataset, "iid", args.seed, clients=n)
    head, private = meddata.binary_init(sites, args.dataset, args.seed)
    clients = [LocalTrainer((x, y, None, None), state, tuple(args.cases), directory=args.directory)
               for (x, y, _, _), state in zip(sites, private, strict=True)]
    save(folder, "sites.csv", [dict(client=i, n_train=len(y), n_val=len(val))
                               for i, (_, y, _, val) in enumerate(sites, 1)])
    rows = []
    print(f"{n} clients, starting {len(args.cases)} full TLS rounds", flush=True)
    started = perf_counter()
    backend = getattr(args, "proof_backend", "py_ecc")
    with verification_pool(session.proof_engine(backend), args.verify_workers) as verifier, \
            session.transport(len(args.cases), clients, proof_backend=backend) as network:
        setup_ms = (perf_counter() - started) * 1000
        print(f"{n} independent clients registered in {setup_ms/1000:.2f} s", flush=True)
        admission = args.admission if args.verify_workers > 1 else None
        if on_batch is not None:
            # Use the ordinary ordered batch API, without per-upload scheduling.
            verifier = _RetainBatch(verifier)
            admission = None
        for t, case in enumerate(args.cases, 1):
            ref = TrainingRound(args.dataset, case, t, sites, head, private, directory=args.directory)
            row = session.trial(*network, args.dataset, case, True, t, t,
                                args.timeout_ms, verifier, training=ref,
                                admission=admission, sum_backend=getattr(args, "sum_backend", "py_ecc"),
                                pairing_workers=getattr(args, "pairing_workers", 1))
            head, private = ref.committed
            if on_batch is not None:
                row["batch_sha256"] = on_batch(n, row["session_tag"], verifier.batch)
            rows.append(row)
            save(folder, "rounds.csv", rows)
            print(f"{n} clients round {t} {case}  val={row['accuracy']:.4f}  "
                  f"time={row['round_ms']/1000:.2f} s  recovery={row['recovery_ms']:.2f} ms  "
                  f"traffic={row['round_tls_B']} B  error={row['max_abs_error']}", flush=True)
    elapsed = (perf_counter() - started) * 1000
    save(folder, "setup.csv", [dict(clients=n, processes=n+1, registration_ms=setup_ms,
                                     experiment_ms=elapsed)])
    # Replay independently from the initial state. Only this path continues in plaintext.
    trace = reference_trace(sites, args.dataset, args.seed, args.reference_rounds, encrypted=rows)
    save(folder, "reference.csv", trace)
    print(f"{n} clients: encrypted prefix matches replay. "
          f"Plain round {args.reference_rounds} val={trace[-1]['accuracy']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clients", nargs="+", type=int, choices=(5, 10, 20), default=[5, 10, 20])
    ap.add_argument("--admission", choices=("batch", "pipeline"), default="batch",
                    help="Verify together after upload or dispatch as each upload is authenticated")
    ap.add_argument("--directory", choices=("full", "compact"), default="full",
                    help="Full signed manifests or recipient-specific signed tree views")
    ap.add_argument("--dataset", choices=("BreastMNIST", "PneumoniaMNIST"), default="BreastMNIST")
    ap.add_argument("--cases", nargs="+", choices=("all_on", "drop20", "repair"),
                    default=["all_on", "drop20"], help="One ordered case per encrypted round")
    ap.add_argument("--reference-rounds", type=int, default=50)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--proof-backend", choices=("py_ecc", "pyblst"), default="py_ecc",
                    help="G1 implementation for generation and verification of range proofs")
    ap.add_argument("--sum-backend", choices=("py_ecc", "pyblst"), default="py_ecc",
                    help="G1 implementation for the server ciphertext sum")
    ap.add_argument("--pairing-workers", type=int, choices=range(1, 6), default=1,
                    help="Server processes used only for aggregate pairing")
    ap.add_argument("--verify-workers", type=int, choices=range(1, 6), default=4)
    ap.add_argument("--timeout-ms", type=int, default=2000)
    args = ap.parse_args()
    if len(set(args.clients)) != len(args.clients) or args.seed < 0 or args.timeout_ms < 50:
        ap.error("Use distinct cohort sizes, a nonnegative seed and a timeout of at least 50 ms")
    if args.admission == "pipeline" and args.verify_workers < 2:
        ap.error("Pipelined verification requires at least two workers")
    if args.reference_rounds < len(args.cases):
        ap.error("Reference must cover all encrypted rounds")
    if args.out.exists():
        ap.error("Choose a new output directory")
    run(args)


def run(args, *, on_batch=None):
    session.proof_engine(getattr(args, "proof_backend", "py_ecc"))
    session.ciphertext_sum.select(getattr(args, "sum_backend", "py_ecc"), session.bp)
    session.ciphertext_sum.check_workers(getattr(args, "pairing_workers", 1), session.P)
    meddata.ensure_file(args.dataset)
    args.out.mkdir(parents=True)
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    cfg.update(split="iid", data_sha256=meddata.SETS[args.dataset][2], clients_per_process=1,
               transport="TLS1.3/TCP/127.0.0.1", threshold=session.T, fault_budget=session.P.F,
               proof_limit=session.P.H, dimension=16, client_clipping=False,
               python=platform.python_version(), ssl=ssl.OPENSSL_VERSION, cpu_count=os.cpu_count())
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    for n in args.clients:
        run_cohort(args.out, args, n, on_batch=on_batch)
    (args.out / "finished.txt").write_text("Complete\n", encoding="utf-8")
