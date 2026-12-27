"""Cross cohort size with post-freeze disconnects using fresh encrypted training attempts."""
import argparse
import json
import os
from pathlib import Path
import platform
import ssl
from time import perf_counter

from fedfe.analysis.dropout_grid import RATES, schedule
from fedfe.analysis.scaling import write_csv


def run_cohort(folder, cfg, n):
    from experiments.compute import RepeatTrainer
    from fedfe.crypto.verification import verification_pool
    from fedfe.datasets import meddata
    from fedfe.recovery import session
    from fedfe.recovery.training import TrainingRound, reference_trace

    folder.mkdir()
    dataset, seed = cfg["dataset"], cfg["seed"]
    sites = meddata.make_data(dataset, "iid", seed, clients=n)
    head, private = meddata.binary_init(sites, dataset, seed)
    plan = list(schedule(cfg["repeat"]))
    cases = tuple(case for _, case in plan)
    trainers = [RepeatTrainer((x, y, None, None), state, cases, directory=cfg["directory"])
                for (x, y, _, _), state in zip(sites, private, strict=True)]
    write_csv(folder / "sites.csv", [dict(client=i, n_train=len(y), n_val=len(v))
                                     for i, (_, y, _, v) in enumerate(sites, 1)])
    write_csv(folder / "reference.csv", reference_trace(sites, dataset, seed, 1))
    rows = []
    print(f"{n} clients, starting {len(plan)} independent attempts", flush=True)
    start = perf_counter()
    with verification_pool(session.bp, cfg["verify_workers"]) as verifier, \
            session.transport(len(plan), trainers) as network:
        registration = (perf_counter() - start) * 1000
        print(f"{n} clients registered in {registration/1000:.2f} s", flush=True)
        for order, (block, case) in enumerate(plan, 1):
            trial = TrainingRound(dataset, case, order, sites, head, private, directory=cfg["directory"])
            row = session.trial(*network, dataset, case, True, 1, order, cfg["timeout_ms"],
                                verifier, training=trial, admission="batch", record_abort=True)
            committed = trial.committed is not None
            session.require(committed == row["recovered"], "Training decision disagrees with recovery")
            if committed:
                reference_trace(sites, dataset, seed, 1, encrypted=[row])
            row.update(block=block, dropout_pct=RATES[case], committed=committed)
            rows.append(row)
            # First attempt is all-online, so its columns include all success-only metrics.
            write_csv(folder / "sessions.csv", rows)
            print(f"{n} clients {order}/{len(plan)} block={block} {case} {row['outcome']} "
                  f"online={row['online']} recovery={row['recovery_ms']:.2f}ms "
                  f"traffic={row['recovery_tls_B']}B round={row['round_ms']/1000:.2f}s", flush=True)
    write_csv(folder / "setup.csv", [dict(clients=n, processes=n+1, registration_ms=registration,
                                          experiment_ms=(perf_counter()-start)*1000)])


def run(args):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    from fedfe.datasets import meddata
    from fedfe.recovery import session

    dataset = "BreastMNIST"
    meddata.ensure_file(dataset)
    args.out.mkdir(parents=True)
    cfg = dict(clients=args.clients, cases=list(RATES), repeat=args.repeat, dataset=dataset,
               data_sha256=meddata.SETS[dataset][2], split="iid", seed=101, reference_rounds=1,
               dimension=16, proof_limit=session.P.H, client_clipping=False, directory="compact",
               threshold=session.T, fault_budget=session.P.F, clients_per_process=1,
               transport="TLS1.3/TCP/127.0.0.1", verify_workers=args.verify_workers,
               timeout_ms=args.timeout_ms, admission="batch", python=platform.python_version(),
               ssl=ssl.OPENSSL_VERSION, cpu_count=os.cpu_count())
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    for n in args.clients:
        run_cohort(args.out / str(n), cfg, n)
    (args.out / "finished.txt").write_text("Complete\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New experiment folder")
    action.add_argument("--plan", action="store_true", help="Preview attempts without running training")
    parser.add_argument("--clients", type=int, nargs="+", choices=(5, 10, 20), default=[5, 10, 20])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--verify-workers", type=int, choices=range(2, 6), default=4)
    parser.add_argument("--timeout-ms", type=int, default=2000)
    args = parser.parse_args()
    if len(set(args.clients)) != len(args.clients) or args.repeat < 1 or args.timeout_ms < 50:
        parser.error("Use distinct cohorts, a positive repeat count and a timeout of at least 50 ms")
    if args.plan:
        groups = len(args.clients) * len(RATES)
        print(json.dumps(dict(clients=args.clients, dropout_pct=list(RATES.values()), groups=groups,
                              attempts=groups*args.repeat, uploads=sum(args.clients)*len(RATES)*args.repeat,
                              threshold=3, expected_stops=args.repeat if 5 in args.clients else 0), indent=2))
        return
    if args.out.exists():
        parser.error("Choose a new output directory")
    run(args)
