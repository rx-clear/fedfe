"""Compare a contact budget with the same number of successful updates on paired paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path

from experiments.convergence import Payload
from fedfe.analysis.convergence import DATASETS, METHODS, RATES
from fedfe.analysis.scaling import write_csv


def simulate(dataset, seed, pct, target, cap):
    import numpy as np
    from experiments.droptrain import initialize
    from fedfe.baselines.comparison import metrics
    from fedfe.recovery.dropout import availability, round_step

    sites, groups, weights = initialize(dataset, seed)
    meter = Payload()
    rounds, scores = [], []
    commits = 0
    for t, mask in enumerate(availability(seed, pct, cap), 1):
        before = groups
        groups, profile, peak = round_step(sites, groups, weights, mask, on_exchange=meter)
        if bool(profile) != (mask.sum() >= 4) or (not profile and groups is not before):
            raise ValueError("Invalid quorum transition")
        commits += int(bool(profile))
        rounds.append(dict(seed=seed, attempt=t, online="".join(map(str, mask.astype(int))),
                           commits=commits, profile=profile, peak=peak))
        if t == target or commits == target:
            for method, models in groups.items():
                if not all(np.isfinite(a).all() for model in models for a in model):
                    raise ValueError("Nonfinite model")
                _, own, common = metrics(sites, models, method in ("FedAvg", "FedProx"))
                for endpoint, active in (("contacts", t == target), ("updates", commits == target)):
                    if active:
                        scores.append(dict(seed=seed, endpoint=endpoint, method=method,
                                           attempts=t, commits=commits, up_B=meter.up[method],
                                           down_B=meter.down[method],
                                           assigned=" ".join(map(str, sum(own).ravel())),
                                           common_correct=" ".join(str(cm.trace()) for cm in common)))
        if commits == target:
            return rounds, scores
    raise RuntimeError(f"{dataset} seed={seed}: reached {commits}/{target} updates at cap {cap}")


def run(args):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    from fedfe.datasets import vision

    args.out.mkdir(parents=True)
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "plan")}
    cfg.update(methods=METHODS, scenario="preflight_unavailable", clients=5, quorum=4,
               alpha=0.5, mu=0.1, no_clipping=True, numpy=vision.np.__version__,
               payload="native_dense_int8_profile_v1")
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    for ds in args.datasets:
        vision.ensure(ds)
        if ds in vision.FILES:
            vision.pools(ds)
        folder = args.out / ds
        folder.mkdir()
        with ProcessPoolExecutor(max_workers=min(args.workers, len(args.seeds))) as pool:
            jobs = {pool.submit(simulate, ds, seed, args.rate, args.target, args.cap): seed
                    for seed in args.seeds}
            results = {}
            for job in as_completed(jobs):
                seed = jobs[job]
                results[seed] = job.result()
                for i, name in enumerate(("rounds.csv", "endpoints.csv")):
                    write_csv(folder / name, [r for s in sorted(results) for r in results[s][i]])
                print(f"{ds} seed={seed} attempts={len(results[seed][0])} {len(results)}/{len(jobs)}",
                      flush=True)
        vision.pools.cache_clear()
    (args.out / "finished.txt").write_text("Complete\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New output directory")
    action.add_argument("--plan", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(101, 111), default=list(range(101, 111)))
    parser.add_argument("--rate", type=int, choices=RATES, default=20)
    parser.add_argument("--target", type=int, default=50)
    parser.add_argument("--cap", type=int, default=2000, help="Fail the study if any seed hits this cap before the target")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if (min(args.workers, args.target) < 1 or args.cap < args.target or
            any(len(set(x)) != len(x) for x in (args.datasets, args.seeds))):
        parser.error("Use unique entries, positive workers and 1 <= target <= cap")
    if args.plan:
        runs = len(args.datasets) * len(args.seeds) * len(METHODS)
        print(json.dumps(dict(datasets=args.datasets, rate=args.rate, target=args.target, methods=METHODS,
                              runs=runs, updates=runs * args.target, cap=args.cap), indent=2))
        return
    if args.out.exists():
        parser.error("Choose a new output directory")
    run(args)
