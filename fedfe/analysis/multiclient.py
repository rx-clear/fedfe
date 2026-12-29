"""Audit full TLS training logs offline. Optionally replay the public-data reference."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

from fedfe.analysis.analyse import check, check_session, check_sum_config, read_sessions
from fedfe.analysis.directory_size import check_components
from fedfe.paths import CONFIGS, RESULTS

METRICS = ("accuracy", "macro_f1", "mean_site_accuracy", "min_site_accuracy")
SUMMARY_FIELDS = ("dataset", "clients", "iteration", "case", "online", "accepted_weight", "accuracy",
                  "macro_f1", "scale", "clipped_coordinates", "max_abs_error",
                  "client_train_max_ms", "client_crypto_median_ms", "upload_ms",
                  "proof_verification_ms", "verification_and_freeze_ms", "decryption_ms",
                  "recovery_ms", "round_ms", "handshake_tls_B", "training_tls_B",
                  "preparation_tls_B", "submission_tls_B", "recovery_tls_B", "round_tls_B")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_reference(folder, cfg, sizes, replay, encrypted):
    trace = read_csv(folder / "reference.csv")
    check(len(trace) == cfg["reference_rounds"] + 1, "Missing plaintext rounds")
    for t, row in enumerate(trace):
        check(int(row["round"]) == t and re.fullmatch("[0-9a-f]{64}", row["model_hash"]),
              "Plaintext model sequence")
        check(all(0 <= float(row[k]) <= 1 for k in METRICS), "Invalid score")
        correct = float(row["accuracy"]) * sum(v for _, v in sizes)
        check(abs(correct - round(correct)) < 1e-9, "Validation count")
    if replay:
        from fedfe.datasets import meddata
        from fedfe.recovery.training import reference_trace
        sites = meddata.make_data(cfg["dataset"], "iid", cfg["seed"], clients=len(sizes))
        check(sizes == [(len(y), len(v)) for _, y, _, v in sites], "Partition replay")
        expected = reference_trace(sites, cfg["dataset"], cfg["seed"], cfg["reference_rounds"],
                                   encrypted=encrypted)
        for t, (row, ref) in enumerate(zip(trace, expected, strict=True)):
            check(row["model_hash"] == ref["model_hash"] and
                  all(abs(float(row[k]) - ref[k]) < 1e-12 for k in METRICS),
                  f"Plaintext replay mismatch at round {t}")
    return trace


def check_admission(row, mode, workers):
    check(mode in ("batch", "pipeline") and row.get("admission", "batch") == mode, "Admission mode")
    if "admission" not in row:
        return  # Original batch sessions have no worker interval counters.
    early = int(row["early_checks"])
    covered, span = row["proof_overlap_ms"], row["dispatch_overlap_ms"]
    active = row["proof_active_ms"]
    check(workers >= 2 and 0 <= early < int(row["clients"]) and (early > 0) == (covered > 0)
          and 0 <= covered <= span <= row["upload_ms"] and covered <= active
          and 0 < active <= row["proof_verification_ms"] + 1e-6 and row["proof_cpu_ms"] > 0
          and 0 < row["client_crypto_mean_ms"] <= row["client_crypto_max_ms"]
          and abs(row["admission_ms"] - row["upload_ms"] - row["verification_and_freeze_ms"]) < 1e-6,
          "Admission timing")
    if mode == "batch":
        check(early == 0 and span == 0, "Batch must wait for the last upload")


def check_round(row, t, cfg, weights, trace, *, order=None, admission=None):
    n = len(weights)
    case = cfg["cases"][t-1]
    check_admission(row, admission or cfg.get("admission", "batch"), cfg["verify_workers"])
    offline = {"all_on": 0, "drop20": n // 5, "drop40": 2*n // 5,
               "drop60": 3*n // 5, "repair": n - 3}[case]
    check(row["dataset"] == cfg["dataset"] and row["mode"] == "end_to_end" and
          int(row["clients"]) == n and row["case"] == case and row["iteration"] == t and
          row["order"] == (t if order is None else order),
          "Unexpected training schedule")
    check(row["cutoff_ms"] == cfg["timeout_ms"] and
          row["disconnect"] == ("tcp_close" if offline else "none"), "Disconnect schedule")
    check_session(row, (n, offline, int(case == "repair"), 0), 16, weights, True,
                  cfg["verify_workers"], extra_phases=("training", "round"))
    check_sum_config(row, cfg)
    check_components(row, cfg)
    check(row["quantization"] == "dynamic" and int(row["scale"]) in (64, 128, 256, 512)
          and int(row["clipped_coordinates"]) == 0 and
          0 <= int(row["max_abs_before_clip"]) <= int(row["limit"]) == 31, "Encoding")
    check(row["before_model"] == trace[t-1]["model_hash"], "Initial model mismatch")
    if row["outcome"] == "confirmed":
        check(row["after_model"] == trace[t]["model_hash"] and
              all(float(row[k]) == float(trace[t][k]) for k in METRICS), "Model or metric mismatch")
        decryption = row["decryption_ms"]
    else:
        # A threshold stop has no decoded sum, model update or evaluation.
        absent = ("after_model", "accepted_weight", "verified_rows", "synthesis_ms", "key_check_ms",
                  "decryption_ms", "ct_per_client_B", "proof_per_client_B", *METRICS)
        check(all(row[k] == "" for k in absent), "Unexpected result after threshold stop")
        decryption = 0
    check(all(math.isfinite(v) and v >= 0 for k, v in row.items() if k.endswith("_ms") and v != "")
          and 0 < row["client_crypto_median_ms"] <= row["client_crypto_max_ms"] <= row["upload_ms"]
          and 0 < row["client_train_max_ms"] <= row["training_ms"]
          and row["upload_ms"] + row["verification_and_freeze_ms"] + row["recovery_ms"]
          + decryption + row["preparation_ms"] <= row["session_ms"]
          and row["session_ms"] + row["training_ms"] <= row["round_ms"] + 1e-6,
          "Training timing")
    # After recovery each responder gets one stats request and sends two float64 timings.
    # MessagePack plus length header is 11 B down / 23 B up, plus one 22 B TLS record each.
    phases = ("training", "preparation", "submission", "recovery")
    for side, size in (("down", 11), ("up", 23)):
        for suffix, overhead in (("B", size + 22), ("app_B", size), ("frames", 1)):
            key = f"_{side}_{suffix}"
            check(row["round" + key] == sum(row[p + key] for p in phases)
                  + overhead * row["responders"], f"Round traffic{key}")


def audit(root, *, replay=False, published=False):
    check((root / "finished.txt").read_text().strip() == "Complete", "Incomplete experiment")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    source = json.loads((CONFIGS / "sources.json").read_text(encoding="utf-8"))[cfg["dataset"]]
    check(cfg["dataset"] in ("BreastMNIST", "PneumoniaMNIST") and cfg["split"] == "iid" and
          cfg["data_sha256"] == source["sha256"] and cfg["seed"] >= 0, "Dataset")
    groups = cfg["clients"]
    check(groups and len(groups) == len(set(groups)) and set(groups) <= {5, 10, 20} and
          1 <= len(cfg["cases"]) <= cfg["reference_rounds"] and
          set(cfg["cases"]) <= {"all_on", "drop20", "repair"}, "Experiment design")
    check(cfg["threshold"] == 3 and cfg["fault_budget"] == 2 and cfg["proof_limit"] == 31
          and cfg["dimension"] == 16 and cfg["client_clipping"] is False
          and cfg["clients_per_process"] == 1 and cfg["transport"] == "TLS1.3/TCP/127.0.0.1"
          and 1 <= cfg["verify_workers"] <= 5 and cfg["timeout_ms"] >= 50, "Protocol settings")
    backend = cfg.get("proof_backend", "py_ecc")
    check(backend in ("py_ecc", "pyblst"), "Unknown proof implementation")
    if published:
        check(backend == "py_ecc" and cfg.get("directory", "full") == "full" and groups == [5, 10, 20]
              and cfg["cases"] == ["all_on", "drop20"] and
              cfg["dataset"] == "BreastMNIST" and cfg["seed"] == 101 and
              cfg["reference_rounds"] == 50 and cfg["verify_workers"] == 4 and
              cfg["timeout_ms"] == 2000, "Published design")
    summary, tags, initial = [], set(), set()
    for n in groups:
        folder = root / str(n)
        sites = read_csv(folder / "sites.csv")
        check([int(s["client"]) for s in sites] == list(range(1, n+1)), "Client roster")
        sizes = [(int(s["n_train"]), int(s["n_val"])) for s in sites]
        check(all(a >= 25 and b > 0 for a, b in sizes) and
              tuple(map(sum, zip(*sizes))) == (source["train"], source["validation"]), "Sample counts")
        rows = read_sessions(folder / "rounds.csv")
        check(len(rows) == len(cfg["cases"]), "Missing encrypted rounds")
        trace = check_reference(folder, cfg, sizes, replay, rows)
        initial.add(trace[0]["model_hash"])
        for t, row in enumerate(rows, 1):
            tag = row["session_tag"]
            check(re.fullmatch("[0-9a-f]{24}", tag) and tag not in tags, "Invalid or repeated session")
            tags.add(tag)
            check_round(row, t, cfg, [a for a, _ in sizes], trace)
            summary.append({**{k: str(row[k]) for k in SUMMARY_FIELDS},
                            "reference_rounds": str(cfg["reference_rounds"]),
                            "reference_final_accuracy": trace[-1]["accuracy"]})
        setup, = read_csv(folder / "setup.csv")
        registration, elapsed = float(setup["registration_ms"]), float(setup["experiment_ms"])
        check(int(setup["clients"]) == n and int(setup["processes"]) == n+1 and
              registration > 0 and registration + sum(r["round_ms"] for r in rows) <= elapsed < math.inf,
              "Process count or duration")
    check(len(initial) == 1, "Different starting heads")
    if published or (root / "summary.csv").exists():
        check(read_csv(root / "summary.csv") == summary, "Stale summary")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--replay", action="store_true", help="Require local data and recompute the full reference")
    ap.add_argument("--plot", type=Path, help="Draw a new SVG from the checked sessions")
    ap.add_argument("--export", type=Path, help="Write summary to a new CSV file")
    args = ap.parse_args()
    rows = audit(args.folder or RESULTS / "multiclient", replay=args.replay, published=args.folder is None)
    if args.export:
        with args.export.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        from fedfe.analysis.multiclient_plot import draw
        draw(rows, args.plot)
    print(f"PASS multiclient: {len(rows)} encrypted rounds, replay={args.replay}")
