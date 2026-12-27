"""Compare batched and pipelined verification with fresh TLS runs of one fixed update."""
import argparse
import json
import os
from pathlib import Path
import platform
import ssl
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from fedfe.core.output_data import save
from fedfe.crypto.verification import verification_pool
from fedfe.datasets import meddata
from fedfe.recovery import session
from fedfe.recovery.training import LocalTrainer, TrainingRound, reference_trace
from fedfe.analysis.compute import schedule


class RepeatTrainer(LocalTrainer):
    """Hold the initial private state fixed across independent benchmark trials."""

    def freeze(self):
        # site_step returns new arrays. Discard them, but keep the monotone session number.
        del self.next_private


def run(args):
    sites = meddata.make_data(args.dataset, "iid", args.seed, clients=args.clients)
    head, private = meddata.binary_init(sites, args.dataset, args.seed)
    plan = list(schedule(args.repeat))
    clients = [RepeatTrainer((x, y, None, None), state, (args.case,) * len(plan),
                             directory=args.directory)
               for (x, y, _, _), state in zip(sites, private, strict=True)]
    root = args.out
    root.mkdir(parents=True)
    cfg = {k: v for k, v in vars(args).items() if k != "out"}
    cfg.update(split="iid", data_sha256=meddata.SETS[args.dataset][2],
               transport="TLS1.3/TCP/127.0.0.1", threshold=session.T, fault_budget=session.P.F,
               proof_limit=session.P.H, dimension=16, client_clipping=False, warmup=1,
               python=platform.python_version(), ssl=ssl.OPENSSL_VERSION, cpu_count=os.cpu_count(),
               sessions=len(plan), reference_rounds=1, cases=[args.case], clients_per_process=1)
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    save(root, "sites.csv", [dict(client=i, n_train=len(y), n_val=len(v))
                             for i, (_, y, _, v) in enumerate(sites, 1)])
    reference = reference_trace(sites, args.dataset, args.seed, 1)
    save(root, "reference.csv", reference)
    rows = []
    print(f"{args.clients} clients, {args.repeat} pairs + warmup, case={args.case}", flush=True)
    start = perf_counter()
    with verification_pool(session.bp, args.verify_workers) as verifier, \
            session.transport(len(plan), clients) as network:
        registered = perf_counter() - start
        print(f"Registered in {registered:.2f}s", flush=True)
        for order, (pair, mode) in enumerate(plan, 1):
            trial = TrainingRound(args.dataset, args.case, order, sites, head, private,
                                  directory=args.directory)
            row = session.trial(*network, args.dataset, args.case, True, 1, order, args.timeout_ms,
                                verifier, training=trial, admission=mode)
            session.require(trial.committed is not None, "Missing authorized aggregate")
            reference_trace(sites, args.dataset, args.seed, 1, encrypted=[row])
            row.update(pair=pair, warmup=pair == 0)
            rows.append(row)
            save(root, "sessions.csv", rows)
            print(f"{order}/{len(plan)} pair={pair} {mode} "
                  f"upload+admission={row['admission_ms']/1000:.2f}s "
                  f"overlap={row['proof_overlap_ms']/1000:.2f}s "
                  f"round={row['round_ms']/1000:.2f}s error={row['max_abs_error']}", flush=True)
    save(root, "setup.csv", [dict(clients=args.clients, processes=args.clients + 1,
                                  registration_ms=registered*1000,
                                  experiment_ms=(perf_counter()-start)*1000)])
    (root / "finished.txt").write_text("Complete\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clients", type=int, choices=(5, 10, 20), default=5)
    ap.add_argument("--case", choices=("all_on", "drop20", "repair"), default="drop20")
    ap.add_argument("--dataset", choices=("BreastMNIST", "PneumoniaMNIST"), default="BreastMNIST")
    ap.add_argument("--directory", choices=("full", "compact"), default="compact")
    ap.add_argument("--repeat", type=int, default=4, help="Number of pairs, excluding warmup")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--verify-workers", type=int, choices=range(2, 6), default=4)
    ap.add_argument("--timeout-ms", type=int, default=2000)
    args = ap.parse_args()
    if args.out.exists() or args.seed < 0 or args.timeout_ms < 50:
        ap.error("Use a new output directory, nonnegative seed and timeout of at least 50 ms")
    if args.repeat < 2 or args.repeat % 2:
        ap.error("Use a positive even number of pairs to balance execution order")
    run(args)
