"""Offline checks and paired statistics for full TLS compute benchmarks."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

from fedfe.analysis.analyse import check, read_sessions
from fedfe.analysis.multiclient import check_reference, check_round, read_csv
from fedfe.paths import CONFIGS, RESULTS


METRICS = (
    "round_ms", "admission_ms", "client_crypto_mean_ms", "client_crypto_max_ms",
    "upload_ms", "verification_and_freeze_ms", "proof_active_ms", "proof_overlap_ms",
    "proof_verification_ms", "proof_cpu_ms", "decryption_ms", "key_check_ms",
    "recovery_ms", "preparation_ms",
)


def schedule(repeat):
    """One excluded warmup then alternate which mode goes first within a pair."""
    if type(repeat) is not int or repeat < 2 or repeat % 2:
        raise ValueError("Expected a positive even number of pairs")
    yield 0, "batch"
    modes = ("batch", "pipeline")
    for pair in range(1, repeat+1):
        for mode in (modes if pair % 2 else reversed(modes)):
            yield pair, mode


def summarize(rows):
    """One observation per mode per pair. Positive savings favor the pipeline."""
    pairs, summary = [], []
    for a, b in zip(rows[1::2], rows[2::2], strict=True):
        batch, pipeline = (a, b) if a["admission"] == "batch" else (b, a)
        for key in METRICS:
            pairs.append(dict(pair=int(a["pair"]), first=a["admission"], metric=key,
                              batch_ms=batch[key], pipeline_ms=pipeline[key],
                              saved_ms=batch[key] - pipeline[key]))
    for key in METRICS:
        sample = [pair for pair in pairs if pair["metric"] == key]
        result = dict(metric=key, pairs=len(sample))
        for column in ("batch", "pipeline", "saved"):
            values = [r[column + "_ms"] for r in sample]
            result[column + "_mean_ms"] = mean(values)
            result[column + "_sd_ms"] = stdev(values)
        baseline = result["batch_mean_ms"]
        result["saved_pct"] = result["saved_mean_ms"] * 100 / baseline if baseline else ""
        result["pipeline_lower_pairs"] = sum(r["saved_ms"] > 0 for r in sample)
        summary.append(result)
    return summary, pairs


def formatted(rows):
    return [{k: f"{v:.6f}" if isinstance(v, float) else str(v) for k, v in r.items()} for r in rows]


def audit(root, *, published=False, replay=False):
    check((root / "finished.txt").read_text().strip() == "Complete", "Unfinished compute run")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    n = cfg["clients"]
    source = json.loads((CONFIGS / "sources.json").read_text(encoding="utf-8"))[cfg["dataset"]]
    check(cfg["dataset"] in ("BreastMNIST", "PneumoniaMNIST") and cfg["seed"] >= 0 and
          source["sha256"] == cfg["data_sha256"] and cfg["split"] == "iid", "Training data")
    check(n in (5, 10, 20) and cfg["case"] in ("all_on", "drop20", "repair")
          and cfg["cases"] == [cfg["case"]] and cfg["reference_rounds"] == cfg["warmup"] == 1
          and 2 <= cfg["verify_workers"] <= 5 and cfg["timeout_ms"] >= 50
          and cfg["transport"] == "TLS1.3/TCP/127.0.0.1" and cfg["clients_per_process"] == 1
          and cfg["proof_limit"] == 31 and cfg["dimension"] == 16 and cfg["threshold"] == 3
          and cfg["fault_budget"] == 2 and cfg["client_clipping"] is False, "Compute configuration")
    if published:
        check(n == 5 and cfg["case"] == "drop20" and cfg["repeat"] == cfg["verify_workers"] == 4
              and cfg["directory"] == "compact" and cfg["seed"] == 101
              and cfg["dataset"] == "BreastMNIST" and cfg["timeout_ms"] == 2000, "Published design")
    sites = read_csv(root / "sites.csv")
    check([int(s["client"]) for s in sites] == list(range(1, n+1)), "Roster")
    sizes = [(int(s["n_train"]), int(s["n_val"])) for s in sites]
    check(all(a >= 25 and b > 0 for a, b in sizes) and
          tuple(map(sum, zip(*sizes))) == (source["train"], source["validation"]), "Sample counts")
    rows = read_sessions(root / "sessions.csv")
    check(len(rows) == cfg["sessions"] == 2*cfg["repeat"]+1, "Incomplete schedule")
    trace = check_reference(root, cfg, sizes, replay, rows[:1])
    tags = set()
    for order, (row, (pair, mode)) in enumerate(zip(rows, schedule(cfg["repeat"]), strict=True), 1):
        check(int(row["pair"]) == pair and row["warmup"] == str(pair == 0)
              and row["admission"] == mode, "Session ordering")
        tag = row["session_tag"]
        check(re.fullmatch("[0-9a-f]{24}", tag) and tag not in tags, "Session reuse")
        tags.add(tag)
        check_round(row, 1, cfg, [a for a, _ in sizes], trace, order=order, admission=mode)
        for key in ("scale", "max_abs_before_clip", "before_model", "after_model", "proof_accepted_ids",
                    "round_tls_B", "recovery_tls_B", "submission_tls_B", "preparation_tls_B"):
            check(row[key] == rows[0][key], f"Unmatched {key}")
        check(all(row[k] > 0 for k in METRICS if k != "proof_overlap_ms"), "Missing timing")
    setup, = read_csv(root / "setup.csv")
    elapsed, registration = float(setup["experiment_ms"]), float(setup["registration_ms"])
    check(int(setup["clients"]) == n and int(setup["processes"]) == n + 1 and
          registration > 0 and registration + sum(r["round_ms"] for r in rows) <= elapsed < math.inf,
          "Duration or process count")
    summary, pairs = summarize(rows)
    for name, data in (("summary.csv", summary), ("paired.csv", pairs)):
        if published or (root / name).exists():
            check(read_csv(root / name) == formatted(data), f"Stale {name}")
    return summary, pairs


def export(folder, summary, pairs):
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary.csv", summary), ("paired.csv", pairs)):
        with (folder / name).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(formatted(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--replay", action="store_true", help="Recompute the fixed update from local data")
    ap.add_argument("--plot", type=Path, help="Draw a new comparison SVG")
    ap.add_argument("--export", type=Path, help="Write summary.csv and paired.csv to a directory")
    args = ap.parse_args()
    summary, pairs = audit(args.folder or RESULTS / "compute", published=args.folder is None,
                           replay=args.replay)
    if args.export:
        export(args.export, summary, pairs)
    if args.plot:
        from fedfe.analysis.multiclient_plot import draw_compute
        draw_compute(summary, args.plot)
    for row in summary:
        print(f"{row['metric']:28s} batch {row['batch_mean_ms']:10.2f} ± {row['batch_sd_ms']:8.2f} "
              f"pipeline {row['pipeline_mean_ms']:10.2f} ± {row['pipeline_sd_ms']:8.2f}")
    print(f"PASS compute: {summary[0]['pairs']} pairs, sample SD, warmup excluded")
