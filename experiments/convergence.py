"""Evaluate each committed model and count serialized model payloads, excluding transport."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path

from fedfe.analysis.convergence import DATASETS, METHODS, RATES
from fedfe.analysis.scaling import write_csv


class Payload:
    """Plain array bytes per client, counted before aggregation. No network headers."""

    def __init__(self):
        self.up = dict.fromkeys(METHODS, 0)
        self.down = dict.fromkeys(METHODS, 0)

    def __call__(self, groups, updates, batch):
        import numpy as np

        packed = batch.values.astype(np.int8)
        if batch.clipped or not np.array_equal(packed, batch.values):
            raise ValueError("Quantized payload must be lossless and unclipped")
        for j, (client, local) in enumerate(updates.items()):
            for method in METHODS[:3]:
                indices = (1, 2) if method == "FedRep" else (0, 1, 2, 3)
                self.down[method] += sum(len(groups[method][client][k].tobytes()) for k in indices)
                self.up[method] += sum(len(local[method][k].tobytes()) for k in indices)
            # Shared float64 head, int8 update, one profile byte in each direction.
            self.down["Dynamic5"] += len(groups["Dynamic5"][client][0].tobytes()) + len(bytes([batch.profile]))
            self.up["Dynamic5"] += len(packed[j].tobytes()) + len(bytes([batch.reports[j]]))


def correct_counts(sites, groups):
    from fedfe.baselines.comparison import pred

    return {m: sum(int((pred(x, params) == y).sum())
                   for (_, _, x, y), params in zip(sites, groups[m], strict=True))
            for m in METHODS}


def simulate(dataset, seed, rates, attempts):
    from experiments.droptrain import initialize
    from fedfe.recovery.dropout import availability, round_step

    sites, initial, weights = initialize(dataset, seed)
    start = correct_counts(sites, initial)
    curves, totals = [], []
    for pct in rates:
        groups, counts = initial, start
        meter = Payload()
        meta = dict(seed=seed, drop_pct=pct)
        curves.append(dict(**meta, attempt=0, online="", profile=0, peak=0, **counts))
        for t, mask in enumerate(availability(seed, pct, attempts), 1):
            groups, profile, peak = round_step(sites, groups, weights, mask, on_exchange=meter)
            if profile:
                counts = correct_counts(sites, groups)
            curves.append(dict(**meta, attempt=t, online="".join("1" if v else "0" for v in mask),
                               profile=profile, peak=peak, **counts))
        for m in METHODS:
            totals.append(dict(**meta, method=m, up_B=meter.up[m], down_B=meter.down[m]))
    return curves, totals


def run(args):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    from fedfe.datasets import vision

    root = args.out
    root.mkdir(parents=True)
    cfg = {k: v for k, v in vars(args).items() if k not in ("out", "plan")}
    cfg.update(methods=METHODS, scenario="preflight_unavailable", clients=5, quorum=4,
               alpha=0.5, mu=0.1, no_clipping=True, numpy=vision.np.__version__,
               payload="native_dense_int8_profile_v1")
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    for ds in args.datasets:
        vision.ensure(ds)
        if ds in vision.FILES:
            vision.pools(ds)
        folder = root / ds
        folder.mkdir()
        with ProcessPoolExecutor(max_workers=min(args.workers, len(args.seeds))) as pool:
            jobs = {pool.submit(simulate, ds, s, args.rates, args.attempts): s for s in args.seeds}
            results = {}
            for future in as_completed(jobs):
                seed = jobs[future]
                results[seed] = future.result()
                for i, name in enumerate(("correct.csv", "payload.csv")):
                    write_csv(folder / name, [r for s in sorted(results) for r in results[s][i]])
                print(f"{ds} seed={seed} {len(results)}/{len(jobs)}", flush=True)
        vision.pools.cache_clear()
    (root / "finished.txt").write_text("Complete\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New output directory")
    action.add_argument("--plan", action="store_true", help="Preview without image or training dependencies")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--rates", type=int, nargs="+", choices=RATES, default=list(RATES))
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(101, 111), default=list(range(101, 111)))
    parser.add_argument("--attempts", type=int, default=50)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if (min(args.attempts, args.workers) < 1 or 0 not in args.rates or
            any(len(x) != len(set(x)) for x in (args.datasets, args.rates, args.seeds))):
        parser.error("Use distinct entries, include 0% dropout and choose positive workers and attempts")
    if args.plan:
        runs = len(args.datasets) * len(args.seeds) * len(args.rates) * len(METHODS)
        print(json.dumps(dict(datasets=args.datasets, rates=args.rates, methods=METHODS,
                              runs=runs, contacts=runs * args.attempts), indent=2))
        return
    if args.out.exists():
        parser.error("Choose a new output directory")
    run(args)
