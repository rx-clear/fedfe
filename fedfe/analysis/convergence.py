"""Offline replay of accuracy, progress and model payloads under random preflight dropout."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from statistics import mean, median, stdev
from pathlib import Path

from fedfe.analysis.analyse import check
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.paths import CONFIGS, RESULTS

DATASETS = ("BreastMNIST", "PneumoniaMNIST", "VesselMNIST3D", "MNIST", "Fashion-MNIST", "CIFAR-10")
METHODS = ("FedAvg", "FedProx", "FedRep", "Dynamic5")
RATES = (0, 10, 20, 30, 40, 50, 60)
VISION = ("MNIST", "Fashion-MNIST", "CIFAR-10")


def payload_bytes(dataset, method):
    """Independent upload/download lengths for one participating client."""
    features = {"CIFAR-10": 3072, "VesselMNIST3D": 28**3}.get(dataset, 784)
    outputs, width = (10, 4) if dataset in VISION else (1, 8)
    if method == "Dynamic5":
        return 16 * outputs + 1, 8 * 16 * outputs + 1
    count = (features + 1) * 16
    if method != "FedRep":
        count += 17 * outputs
    return count * width, count * width


def design(cfg, published):
    ds, seeds, rates = cfg["datasets"], cfg["seeds"], cfg["rates"]
    for axis, allowed in ((ds, DATASETS), (seeds, range(101, 111)), (rates, RATES)):
        check(axis and len(axis) == len(set(axis)) and set(axis) <= set(allowed), "Duplicate or invalid axis")
    check(0 in rates and type(cfg["attempts"]) is int and cfg["attempts"] > 0
          and cfg["methods"] == list(METHODS) and cfg["clients"] == 5 and cfg["quorum"] == 4
          and cfg["alpha"] == 0.5 and cfg["mu"] == 0.1 and cfg["no_clipping"] is True
          and cfg["scenario"] == "preflight_unavailable" and cfg["payload"] == "native_dense_int8_profile_v1",
          "Unexpected experiment design")
    if published:
        check(ds == list(DATASETS) and rates == list(RATES) and seeds == list(range(101, 111))
              and cfg["attempts"] == 50, "Published study changed")


def availability(cfg):
    """Regenerate the paired schedules independently of the training loop."""
    import numpy as np

    schedules, table = {}, []
    n, seeds = cfg["attempts"], sorted(cfg["seeds"])
    for pct in sorted(cfg["rates"]):
        commits = []
        for seed in seeds:
            rng = np.random.Generator(np.random.PCG64([20261225, seed, 447]))
            mask = rng.uniform(size=(n, 5)) >= pct / 100
            bits = ["".join(map(str, row)) for row in mask.astype(int)]
            counts = [s.count("1") for s in bits]
            links = [k if k >= 4 else 0 for k in counts]
            schedules[seed, pct] = (bits, links)
            commits.append(sum(k > 0 for k in links))
        p = pct / 100
        table.append(dict(drop_pct=pct, seeds=len(seeds), attempts=n, mean_commits=round(mean(commits), 6),
                          update_pct=round(100 * mean(commits) / n, 6), complete_runs=commits.count(n),
                          min_commits=min(commits), max_commits=max(commits),
                          theoretical_update_pct=round(100 * ((1-p)**5 + 5*p*(1-p)**4), 6)))
    return schedules, table


def check_dataset(folder, ds, n, size, schedules):
    """Validate each path, skipping no failed contacts, and reconcile legacy endpoints."""
    curves, totals = defaultdict(list), {}
    for row in read_csv(folder / "correct.csv"):
        curves[int(row["seed"]), int(row["drop_pct"])].append(row)
    for row in read_csv(folder / "payload.csv"):
        key = int(row["seed"]), int(row["drop_pct"]), row["method"]
        check(key not in totals, "Duplicate payload")
        totals[key] = int(row["up_B"]), int(row["down_B"])
    check(curves.keys() == schedules.keys() and
          set(totals) == {(*key, m) for key in schedules for m in METHODS}, "Incomplete run grid")
    previous = RESULTS / "dropout" / ds
    archived = {(int(r["seed"]), int(r["drop_pct"]), r["method"]): r
                for r in read_csv(previous / "runs.csv")}
    matched, initial = 0, {}
    counts = {}
    for (seed, pct), (bits, links) in schedules.items():
        rows = curves[seed, pct]
        check(len(rows) == n+1 and rows[0]["online"] == "", "Missing initial model or attempt")
        for t, row in enumerate(rows):
            check(int(row["attempt"]) == t and (not t or row["online"] == bits[t-1]), "Incorrect schedule")
            profile, peak = int(row["profile"]), int(row["peak"])
            if t and links[t-1]:
                check(1 <= profile <= 6 and 0 <= peak <= (8, 16, 31, 31, 31, 31)[profile-1],
                      "Invalid quantization record")
            else:
                check(profile == peak == 0 and (not t or all(row[m] == rows[t-1][m] for m in METHODS)),
                      "Model changed without quorum")
        for method in METHODS:
            key = seed, pct, method
            values = [int(r[method]) for r in rows]
            check(all(0 <= x <= size for x in values), "Invalid number correct")
            check(values[0] == initial.setdefault((seed, method), values[0]), "Different starting scores")
            counts[key] = values
            expected = tuple(sum(links)*length for length in payload_bytes(ds, method))
            check(totals[key] == expected, "Serialized payload length differs")
            if n == 50 and pct <= 50:
                old = archived[key]
                check(int(old["commits"]) == sum(bool(k) for k in links)
                      and abs(100 * values[-1] / size - float(old["accuracy_pct"])) < 1e-8,
                      f"Published endpoint mismatch: {ds} {key}")
                matched += 1
    return counts, totals, matched


def first_hit(values, target):
    """Index zero represents an initial hit. A missing hit stays censored."""
    return next((i for i, correct in enumerate(values) if correct >= target), None)


def summarize(ds, cfg, size, counts, totals, schedules):
    n, seeds = cfg["attempts"], sorted(cfg["seeds"])
    # Compare all methods with the same target. Integer ceiling avoids floating-point ties.
    baseline = sum(counts[s, 0, "FedAvg"][-1] for s in seeds)
    target = (9 * baseline + 10 * len(seeds) - 1) // (10 * len(seeds))
    rows, curves = [], {}
    for pct in sorted(cfg["rates"]):
        for method in METHODS:
            trajectories = [counts[s, pct, method] for s in seeds]
            final = [100*t[-1]/size for t in trajectories]
            curve = [100*mean(step)/size for step in zip(*trajectories, strict=True)]
            curves[ds, pct, method] = curve
            hits = [first_hit(path, target) for path in trajectories]
            reached = [t for t in hits if t is not None]
            bytes_per_client = sum(payload_bytes(ds, method))
            clients = [schedules[s, pct][1] for s in seeds]
            updates = sum(k > 0 for links in clients for k in links)
            target_bytes = [sum(links[:t]) * bytes_per_client
                            for links, t in zip(clients, hits, strict=True) if t is not None]
            paired = [counts[s, pct, method][-1] - counts[s, pct, "FedAvg"][-1] for s in seeds]
            loss = [counts[s, pct, method][-1] - counts[s, 0, method][-1] for s in seeds]
            up, down = [mean(v) for v in zip(*(totals[s, pct, method] for s in seeds), strict=True)]
            rows.append(dict(
                dataset=ds, eval_split="test" if ds in VISION else "validation", drop_pct=pct,
                method=method, seeds=len(seeds), attempts=n, initial_pct=round(curve[0], 6),
                final_pct=round(mean(final), 6), final_sd_pp=round(stdev(final), 6) if len(seeds)>1 else "",
                mean_over_contacts_pct=round(mean(curve[1:]), 6), target_pct=round(100*target/size, 6),
                reached=len(reached), initial_hits=hits.count(0),
                median_contact_if_reached=median(reached) if reached else "",
                median_B_if_reached=median(target_bytes) if target_bytes else "",
                capped_mean_contacts=round(mean(n if t is None else t for t in hits), 6),
                vs_fedavg_pp=round(100*mean(paired)/size, 6), wins=sum(d > 0 for d in paired),
                ties=paired.count(0), vs_no_drop_pp=round(100*mean(loss)/size, 6),
                pooled_B_per_update=round((up+down)*len(seeds)/updates, 6) if updates else "",
                mean_up_B=round(up, 6), mean_down_B=round(down, 6), mean_total_B=round(up+down, 6)))
    return rows, curves


def compute(root, *, published=False):
    check((root / "finished.txt").read_text().strip() == "Complete", "Incomplete study")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    design(cfg, published)
    schedules, completion = availability(cfg)
    sources = json.loads((CONFIGS / "sources.json").read_text(encoding="utf-8"))
    summary, curves, hashes, matched = [], {}, {}, 0
    for ds in cfg["datasets"]:
        size = sources[ds]["test" if ds in VISION else "validation"]
        counts, totals, same = check_dataset(root / ds, ds, cfg["attempts"], size, schedules)
        matched += same
        table, paths = summarize(ds, cfg, size, counts, totals, schedules)
        summary.extend(table)
        curves.update(paths)
        for name in ("correct.csv", "payload.csv"):
            hashes[f"{ds}/{name}"] = sha256((root / ds / name).read_bytes()).hexdigest()
    runs = len(summary) * len(cfg["seeds"])
    commits = sum(sum(bool(k) for k in links) for _, links in schedules.values())
    report = dict(status="PASS", runs=runs, contacts=runs*cfg["attempts"], schedules=len(schedules),
                  updates=commits*len(cfg["datasets"])*len(METHODS), matched_endpoints=matched,
                  raw_sha256=hashes)
    return summary, completion, curves, report


def audit(root, *, published=False):
    result = compute(root, published=published)
    for name, records in zip(("summary.csv", "completion.csv"), result[:2], strict=True):
        if published or (root / name).exists():
            expected = [{k: str(v) for k, v in row.items()} for row in records]
            check(read_csv(root / name) == expected, f"Stale {name}")
    if published or (root / "audit.json").exists():
        check(json.loads((root / "audit.json").read_text(encoding="utf-8")) == result[-1], "Stale audit")
    return result


def export(folder, summary, completion, report):
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / name).exists() for name in ("summary.csv", "completion.csv", "audit.json")):
        raise FileExistsError("Choose a directory without exported files")
    write_csv(folder / "summary.csv", summary)
    write_csv(folder / "completion.csv", completion)
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=RESULTS / "convergence")
    parser.add_argument("--export", type=Path, help="Write audited tables and checksums")
    parser.add_argument("--plot", type=Path, help="Write mean learning curves to a new SVG")
    parser.add_argument("--by-rate", type=Path, help="Write final accuracies across dropout rates to a new SVG")
    parser.add_argument("--rate", type=int, help="Dropout percentage for the plot (default 40 if present)")
    args = parser.parse_args()
    summary, completion, curves, report = audit(args.directory)
    rates = [r["drop_pct"] for r in completion]
    pct = args.rate if args.rate is not None else (40 if 40 in rates else max(rates))
    if pct not in rates:
        parser.error("Choose a measured dropout rate")
    if args.export:
        export(args.export, summary, completion, report)
    if args.plot or args.by_rate:
        from fedfe.analysis.convergence_plot import draw

        if args.plot:
            draw(summary, curves, pct, args.plot)
        if args.by_rate:
            draw(summary, curves, None, args.by_rate)
    print(json.dumps(report, indent=2))
