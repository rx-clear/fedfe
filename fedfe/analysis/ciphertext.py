"""Rebuild same-ciphertext comparisons and three server configurations from local records."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
import re
from statistics import median
from tempfile import TemporaryDirectory

from experiments.ciphertext import plan
from experiments.protocols import FIXTURES, fixtures
from fedfe.analysis import multiclient
from fedfe.analysis.analyse import check, check_session, check_sum_times, collect, read_sessions
from fedfe.analysis.ciphertext_plot import render
from fedfe.analysis.convergence import DATASETS
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.crypto.ciphertext_sum import BACKENDS, STAGES
from fedfe.paths import RESULTS


ARCHIVE = RESULTS / "ciphertext"
VARIANTS = (*BACKENDS, "pool")


def session_bounds(row):
    fields = ("preparation_ms", "upload_ms", "verification_and_freeze_ms", "recovery_ms",
              "synthesis_ms", "key_check_ms", "decryption_ms")
    check(all(isfinite(row[k]) and row[k] > 0 for k in (*fields, "session_ms"))
          and sum(row[k] for k in fields) <= row["session_ms"]+.01, "Inconsistent session times")
    check(row["cutoff_ms"] == 250 and row["case"] == "all5" and row["mode"] == "end_to_end",
          "Unexpected fixture schedule")


def serial(root):
    check((root / "finished.txt").read_text().strip() == "Complete", "Unfinished serial study")
    cfg = json.loads((root / "config.json").read_text())
    check(cfg["proof_backend"] == "pyblst" and cfg["versions"]["pyblst"] == "0.3.15"
          and cfg["clients"] == cfg["verify_workers"] == 5 and cfg["quorum"] == 4 and cfg["threshold"] == 3
          and cfg["datasets"] == list(DATASETS) and cfg["warmup"] == cfg["repeat"] == 1
          and cfg["case"] == "all5" and cfg["timeout_ms"] == 250 and cfg["transport"] == "TLS1.3/TCP/127.0.0.1"
          and cfg["fixture_sha256"] == sha256(FIXTURES.read_bytes()).hexdigest(), "Serial configuration")
    data = fixtures()
    rows = read_sessions(root / "raw.csv")
    pairs = []
    for i, (row, spec) in enumerate(zip(rows, plan(), strict=True), 1):
        ds, trial, engine = spec
        fx = data[ds]
        check((row["dataset"], row["iteration"], row["sum_backend"]) == spec and row["order"] == i
              and int(row.get("pairing_workers", 1)) == 1, "Serial run order")
        check_session(row, (5, 0, 0, 0), fx["dim"], fx["w"], True, 5)
        session_bounds(row)
        check({engine, row["replay_backend"]} == set(BACKENDS)
              and int(row["matched_points"]) == fx["dim"], "Unmatched ciphertext replay")
        check_sum_times(row, "replay_")
        if trial:
            stats = dict(dataset=ds, dim=fx["dim"], order=i, first=engine, matched_points=fx["dim"])
            for name in BACKENDS:
                prefix = "" if engine == name else "replay_"
                for k in STAGES[:3]:
                    stats[f"{name}_{k}"] = row[prefix+k]
            stats["same_batch_speedup"] = stats["py_ecc_ct_sum_ms"]/stats["pyblst_ct_sum_ms"]
            pairs.append(stats)
    return rows, pairs


def pooled(root):
    cfg, rows = collect(root / "pool")
    order = list(DATASETS)
    Random(101).shuffle(order)
    check([r["dataset"] for r in rows] == [DATASETS[0], *order] and rows[0]["iteration"] == 0
          and (root / "pool" / "finished.txt").read_text().strip() == "Complete", "Pairing pool order")
    check(cfg["full"] is True and cfg["cases"] == ["all5"] and cfg["cases_definition"]["all5"] == [5, 0, 0, 0]
          and cfg["datasets"] == list(DATASETS) and cfg["repeat"] == cfg["warmup"] == 1
          and cfg["verify_workers"] == 5 and cfg["pairing_workers"] == 4 and cfg["order_seed"] == 101 and cfg["timeout_ms"] == 250
          and cfg["proof_backend"] == cfg["sum_backend"] == "pyblst", "Pairing pool configuration")
    for row in rows:
        session_bounds(row)
    return rows


def compare(raw, pool_rows):
    sessions = {ds: {} for ds in DATASETS}
    tags = set()
    for row in [*raw, *pool_rows]:
        tag = row["session_tag"]
        check(re.fullmatch("[0-9a-f]{24}", tag) and tag not in tags, "Missing or duplicate session")
        tags.add(tag)
        if row["iteration"] == 0:
            continue
        mode = "pool" if int(row.get("pairing_workers", 1)) == 4 else row["sum_backend"]
        sessions[row["dataset"]][mode] = row
    summary, phases = [], []
    for ds, group in sessions.items():
        check(group.keys() == set(VARIANTS), "Missing implementation")
        a, b, c = (group[k] for k in VARIANTS)
        for key in ("dim", "accepted_weight", "proof_per_client_B", "ct_per_client_B", "coordinates_checked"):
            check(a[key] == b[key] == c[key], "Different benchmark inputs")
        result = dict(dataset=ds, dim=a["dim"])
        for name, row in group.items():
            result[name+"_ms"] = row["session_ms"]
            result[name+"_tls_B"] = row["measured_phases_tls_B"]
            phases.append(dict(dataset=ds, dim=row["dim"], variant=name,
                               pairing_workers=int(row.get("pairing_workers", 1)),
                               **{k: row[k] for k in (*STAGES, "decryption_ms", "session_ms")},
                               pairing_pct=100*row["pairing_ms"]/row["session_ms"]))
        result.update(sum_change_pct=100*(1-b["session_ms"]/a["session_ms"]),
                      pool_change_pct=100*(1-c["session_ms"]/b["session_ms"]),
                      combined_change_pct=100*(1-c["session_ms"]/a["session_ms"]),
                      combined_speedup=a["session_ms"]/c["session_ms"])
        summary.append(result)
    return summary, phases


def by_dimension(pairs, summary, phases):
    results = []
    for dim in (16, 160):
        same = [r for r in pairs if r["dim"] == dim]
        sessions = [r for r in summary if r["dim"] == dim]
        check(len(same) == 6 and len(sessions) == 3, "Dimension coverage")
        result = dict(dim=dim, matched_batches=len(same), datasets=len(sessions))
        for records, fields in ((same, ("py_ecc_ct_sum_ms", "pyblst_ct_sum_ms", "same_batch_speedup")),
                                (sessions, ("py_ecc_ms", "pyblst_ms", "pool_ms", "sum_change_pct",
                                            "pool_change_pct", "combined_change_pct", "combined_speedup"))):
            for k in fields:
                result["median_"+k] = median(r[k] for r in records)
        for mode in VARIANTS:
            subset = [r for r in phases if r["dim"] == dim and r["variant"] == mode]
            result[f"median_{mode}_pairing_pct"] = median(r["pairing_pct"] for r in subset)
        results.append(result)
    return results


def training(root, replay=False):
    groups = {}
    reference = None
    for label in VARIANTS:
        folder = root / "training" / label
        cfg = json.loads((folder / "config.json").read_text())
        check(cfg["clients"] == [5] and cfg["dataset"] == "BreastMNIST" and cfg["seed"] == 101
              and cfg["cases"] == ["all_on", "drop20", "repair"] and cfg["reference_rounds"] == 50
              and cfg["timeout_ms"] == 2000 and cfg["admission"] == "batch" and cfg["directory"] == "full"
              and cfg["proof_backend"] == "pyblst" and cfg["verify_workers"] == 4
              and cfg["pairing_workers"] == (4 if label == "pool" else 1)
              and cfg["sum_backend"] == ("py_ecc" if label == "py_ecc" else "pyblst"), "Training configuration")
        multiclient.audit(folder, replay=replay)
        common = [read_csv(folder / "5" / name) for name in ("sites.csv", "reference.csv")]
        check(reference is None or reference == common, "Different sites or plaintext trajectories")
        reference = common
        groups[label] = read_sessions(folder / "5" / "rounds.csv")
    summary = []
    tags = [r["session_tag"] for records in groups.values() for r in records]
    check(len(tags) == len(set(tags)) == 9, "Duplicate or missing training sessions")
    for rows in zip(*groups.values(), strict=True):
        a, b, c = rows
        for k in ("case", "after_model", "before_model", "accepted_weight", "scale", "responders",
                  "resends", "max_abs_error", *multiclient.METRICS):
            check(a[k] == b[k] == c[k], f"Encrypted round mismatch: {k}")
        summary.append(dict(iteration=a["iteration"], case=a["case"], responders=a["responders"],
                            resends=a["resends"], accuracy=a["accuracy"], accepted_weight=a["accepted_weight"],
                            after_model=a["after_model"], max_abs_error=a["max_abs_error"],
                            **{label+"_round_ms": r["round_ms"] for label, r in zip(VARIANTS, rows, strict=True)}))
    return summary


def audit(root=ARCHIVE, *, export=False, replay=False):
    raw, pairs = serial(root)
    parallel = pooled(root)
    summary, phases = compare(raw, parallel)
    paths = [prefix+name for prefix in ("", "pool/") for name in ("config.json", "raw.csv", "finished.txt")]
    tables = {"paired.csv": pairs, "summary.csv": summary, "phases.csv": phases,
              "by_dimension.csv": by_dimension(pairs, summary, phases)}
    if (root / "training").exists() or root.resolve() == ARCHIVE.resolve() or replay:
        tables["training.csv"] = training(root, replay)
        for name in VARIANTS:
            paths.extend("training/"+name+"/"+p for p in ("config.json", "finished.txt", "5/sites.csv",
                         "5/setup.csv", "5/rounds.csv", "5/reference.csv"))
    else:
        check(not (root / "training.csv").exists(), "Missing training data")
    report = dict(status="PASS", full_sessions=len(phases), warmups=2, matched_batches=len(pairs),
                  matched_points=sum(r["matched_points"] for r in pairs),
                  verified_coordinates=sum(r["dim"] for r in phases),
                  training_rounds=len(tables.get("training.csv", []))*len(VARIANTS),
                  max_abs_error=max(r["max_abs_error"] for r in [*raw, *parallel]),
                  sha256={p: sha256((root/p).read_bytes()).hexdigest() for p in paths})
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        for name, rows in tables.items():
            write_csv(dest / name, [{k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}
                                    for r in rows])
        (dest / "timing.svg").write_text(render(summary), encoding="utf-8")
        (dest / "audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        for f in dest.iterdir():
            target = root / f.name
            if export:
                check(root.resolve() != ARCHIVE.resolve(), "Use a new results directory")
                target.write_bytes(f.read_bytes())
            else:
                check(target.read_bytes() == f.read_bytes(), f"Changed {f.name}")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ARCHIVE)
    p.add_argument("--export", action="store_true", help="Write reports in a new results directory")
    p.add_argument("--replay", action="store_true", help="Replay all training records from the public data")
    args = p.parse_args()
    print(json.dumps(audit(args.root, export=args.export, replay=args.replay), indent=2))
