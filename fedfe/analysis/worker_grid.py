"""Rebuild verification results and per-cohort process choices from the raw logs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median, stdev

from fedfe.analysis import multiclient, scaling
from fedfe.analysis.analyse import check
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.paths import RESULTS

DIM = 16
TOLERANCE = 0.05


def check_batches(root, clients, inputs):
    """Link every client fingerprint to an authenticated and committed training round."""
    check(len(inputs) == sum(clients), "Missing or extra verification inputs")
    size = scaling.sizes(DIM)
    rows = iter(inputs)
    batches, seen = {}, set()
    for n in clients:
        session, = read_csv(root / str(n) / "rounds.csv")
        digests = []
        for client in range(1, n + 1):
            row = next(rows)
            check((int(row["clients"]), int(row["client"]), int(row["dimension"])) == (n, client, DIM)
                  and row["session_tag"] == session["session_tag"], "Unexpected input or session")
            check((int(row["ciphertext_B"]), int(row["proof_B"])) == size, "Incorrect input size")
            digest = row["sha256"]
            check(re.fullmatch("[0-9a-f]{64}", digest) and digest not in seen, "Invalid or reused input")
            seen.add(digest)
            digests.append(digest)
        batches[n, DIM] = scaling.batch_id(digests)
        check(batches[n, DIM] == session["batch_sha256"], "Training batch mismatch")
    return batches


def summarize(samples):
    """Choose by median, breaking ties with fewer workers. Align wins by repeat."""
    rows = scaling.summarize(samples)
    choices = []
    for n in sorted({r["clients"] for r in rows}):
        group = [r for r in rows if r["clients"] == n]
        times = {r["workers"]: samples[r["workers"], n, DIM] for r in group}
        centers = {w: median(t) for w, t in times.items()}
        best = min(centers, key=lambda w: (centers[w], w))
        lean = min(w for w, ms in centers.items() if ms <= centers[best] * (1 + TOLERANCE))
        wins = [min(times, key=lambda w: (times[w][i], w)) for i in range(len(times[best]))]
        for row in group:
            w = row["workers"]
            t = times[w]
            row.update(mean_ms=round(mean(t), 6), sd_ms=round(stdev(t), 6) if len(t) > 1 else "",
                       wins=wins.count(w), gap_pct=round(100 * (centers[w] / centers[best] - 1), 3))
        fastest = next(r for r in group if r["workers"] == best)
        choices.append(dict(clients=n, repeats=len(wins), fastest_workers=best, wins=wins.count(best),
                            median_ms=fastest["median_ms"], speedup_vs_serial=fastest["speedup_vs_serial"],
                            within_5pct_workers=lean, within_5pct_ms=round(centers[lean], 6),
                            penalty_pct=round(100 * (centers[lean] / centers[best] - 1), 3)))
    return rows, choices


def compute(folder, *, replay=False, published=False):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    root = folder / "training"
    training = json.loads((root / "config.json").read_text(encoding="utf-8"))
    clients = cfg["clients"]
    cases = scaling.scenarios(cfg["workers"], clients, [cfg["dimension"]], grid=True)
    check((cfg["dimension"], cfg["mode"], cfg["width"], cfg["limit"], cfg["warmup_dimensions"])
          == (DIM, "joint", 32, 31, 1) and type(cfg["order_seed"]) is int, "Verification settings")
    expected = dict(clients=clients, dataset="BreastMNIST", cases=["drop20"], seed=101,
                    reference_rounds=1, admission="batch", directory="compact", timeout_ms=2000,
                    verify_workers=4, python=cfg["python"], cpu_count=cfg["logical_cpus"])
    check(all(training[k] == v for k, v in expected.items()), "Different input preparation")
    if published:
        check(clients == [5, 10, 20] and cfg["workers"] == [1, 2, 3, 4, 5] and cfg["repeat"] == 3
              and cfg["order_seed"] == 101, "Published grid changed")
    rounds = multiclient.audit(root, replay=replay)
    inputs = read_csv(folder / "inputs.csv")
    batches = check_batches(root, clients, inputs)
    samples, report = scaling.check_trials(folder, cfg, cases, batches, len(inputs))
    rows, choices = summarize(samples)
    report.update(training_rounds=len(rounds),
                  inputs_sha256=sha256((folder / "inputs.csv").read_bytes()).hexdigest())
    return rows, choices, report


def finalize(folder):
    rows, choices, report = compute(folder)
    write_csv(folder / "summary.csv", rows)
    write_csv(folder / "choices.csv", choices)
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


def audit(folder, *, replay=False, published=False):
    rows, choices, report = compute(folder, replay=replay, published=published)
    for name, records in (("summary.csv", rows), ("choices.csv", choices)):
        expected = [{k: str(v) for k, v in row.items()} for row in records]
        check(read_csv(folder / name) == expected, f"Stale {name}")
    check(json.loads((folder / "audit.json").read_text(encoding="utf-8")) == report, "Stale audit")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=RESULTS / "worker_grid")
    parser.add_argument("--replay", action="store_true", help="Rerun plaintext training on the public dataset")
    parser.add_argument("--plot", type=Path, help="Draw checked timing ranges in a new SVG")
    args = parser.parse_args()
    report = audit(args.directory, replay=args.replay)
    if args.plot:
        from fedfe.analysis.worker_grid_plot import draw

        draw(read_csv(args.directory / "summary.csv"), args.plot)
    print(json.dumps(report, indent=2))
