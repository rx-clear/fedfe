"""Compare aggregation components on shared integer updates from real training."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import tempfile

from fedfe.analysis.convergence import DATASETS
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.paths import RESULTS

_SETUP = None


def capture(dataset, pct, seed=101):
    """Keep individual updates in memory. Check the stopping rule and both evaluations."""
    from experiments.droptrain import initialize
    from fedfe.baselines.comparison import metrics
    from fedfe.recovery.dropout import availability, round_step

    sites, groups, weights = initialize(dataset, seed)
    folder = RESULTS / "fixed_updates" / str(pct) / dataset
    previous = [r for r in read_csv(folder / "rounds.csv") if int(r["seed"]) == seed]
    endpoint, = [r for r in read_csv(folder / "endpoints.csv") if int(r["seed"]) == seed
                 and r["method"] == "Dynamic5" and r["endpoint"] == "updates"]
    batches = []

    def record(_, uploads, batch):
        if batch.clipped or not batch.accepted().all():
            raise ValueError("Unexpected clipping or rejection")
        batches.append(dict(clients=list(map(int, uploads)), weights=[int(weights[i]) for i in uploads],
                            scale=int(batch.scale), vectors=batch.values.tolist()))

    for mask, r in zip(availability(seed, pct, len(previous)), previous, strict=True):
        groups, profile, peak = round_step(sites, groups, weights, mask, on_exchange=record)
        if ("".join(map(str, mask.astype(int))) != r["online"] or int(r["profile"]) != profile
                or peak != int(r["peak"]) or int(r["commits"]) != len(batches)):
            raise ValueError("Training trace changed")
    _, own, common = metrics(sites, groups["Dynamic5"])
    if (len(batches) != 50 or int(endpoint["attempts"]) != len(previous)
            or " ".join(map(str, sum(own).ravel())) != endpoint["assigned"]
            or " ".join(str(cm.trace()) for cm in common) != endpoint["common_correct"]):
        raise ValueError("Reference endpoint changed")
    return batches


def collect_inputs(pool, folder):
    jobs = {pool.submit(capture, ds, rate): (ds, rate) for ds in DATASETS for rate in (20, 40)}
    for job in as_completed(jobs):
        ds, rate = jobs[job]
        batches = job.result()
        (folder / f"{ds}-{rate}.json").write_text(json.dumps(batches), encoding="utf-8")
        print(f"{ds} {rate}%: verified {len(batches)} updates", flush=True)


def warmup(setup, fx):
    from experiments.protocols import prepare
    from fedfe.crypto.sum_bench import MODES, measure

    global _SETUP
    _SETUP = setup
    for mode in MODES:
        measure(mode, prepare(fx["q"], fx["w"]), fx["w"], setup)


def evaluate(job):
    from random import Random
    from experiments.protocols import prepare, digest
    from fedfe.crypto.sum_bench import MODES, measure

    ds, pct, update, batch = job
    weights = batch["weights"]
    rows = prepare(batch["vectors"], weights)
    reference = tuple(map(sum, zip(*rows, strict=True)))
    metadata = dict(dataset=ds, drop_pct=pct, update=update,
                    online="".join(str(int(i in batch["clients"])) for i in range(5)),
                    weight=sum(weights), dim=len(reference), scale=batch["scale"],
                    reference_sha256=digest(reference))
    order = list(MODES)
    Random(f"101/{ds}/{pct}/{update}").shuffle(order)
    results = []
    for pos, mode in enumerate(order, 1):
        elapsed, size = measure(mode, rows, weights, _SETUP)
        results.append(dict(**metadata, position=pos, mode=mode,
                            verified_as="encoded" if mode == "HybridAlpha-encoded" else "integer",
                            verified_coordinates=len(reference), ns=elapsed, vector_B=size))
    return results


def run_components(folder, out, workers):
    from hashlib import sha256
    from importlib.metadata import version
    from platform import python_version
    from random import Random
    from time import perf_counter_ns
    from experiments.protocols import FIXTURES, fixtures
    from fedfe.crypto.sum_bench import parameters

    out.mkdir(parents=True, exist_ok=False)
    jobs = []
    public = fixtures()
    for ds in DATASETS:
        fx = public[ds]
        jobs.append((ds, 0, 1, dict(clients=list(range(5)), vectors=fx["q"],
                                    weights=fx["w"], scale=fx["scale"])))
        for pct in (20, 40):
            batches = json.loads((folder / f"{ds}-{pct}.json").read_text(encoding="utf-8"))
            jobs.extend((ds, pct, i, b) for i, b in enumerate(batches, 1))
    Random(101).shuffle(jobs)
    start = perf_counter_ns()
    setup = parameters()
    setup_ns = perf_counter_ns()-start
    cfg = dict(seed=101, updates=50, rates=[20, 40], fixture_round=1, warmup_per_worker=1,
               bits=2048, workers=workers, setup_ns=setup_ns, python=python_version(),
               versions={k: version(k) for k in ("gmpy2", "phe", "pycryptodome", "PyNaCl", "cryptography")},
               fixture_sha256=sha256(FIXTURES.read_bytes()).hexdigest())
    (out / "config.json").write_text(json.dumps(cfg, indent=2)+"\n", encoding="utf-8")
    rows = {ds: [] for ds in DATASETS}
    with ProcessPoolExecutor(max_workers=workers, initializer=warmup,
                             initargs=(setup, public["BreastMNIST"])) as pool:
        futures = [pool.submit(evaluate, job) for job in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            group = f.result()
            rows[group[0]["dataset"]].extend(group)
            if i % 30 == 0 or i == len(jobs):
                for ds, results in rows.items():
                    if results:
                        write_csv(out / f"{ds}.csv", sorted(results, key=lambda r: (
                            r["drop_pct"], r["update"], r["position"])))
                print(f"Verified {i}/{len(jobs)} batches", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New study root, writes into OUT/cores")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1 or (args.out / "cores").exists():
        parser.error("Use a positive worker count and a new cores directory")
    with tempfile.TemporaryDirectory(prefix="fedfe-updates-") as tmp:
        with ProcessPoolExecutor(max_workers=min(3, args.workers)) as pool:
            collect_inputs(pool, Path(tmp))
        run_components(Path(tmp), args.out / "cores", args.workers)
