"""Offline design and audit of independent post-freeze training attempts."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

from fedfe.analysis.analyse import check, read_sessions
from fedfe.analysis.multiclient import check_reference, check_round
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.paths import CONFIGS, RESULTS

RATES = {"all_on": 0, "drop20": 20, "drop40": 40, "drop60": 60}


def schedule(repeat):
    """Each block measures all four cases once, with rotating positions."""
    if type(repeat) is not int or repeat < 1:
        raise ValueError("Use at least one repetition")
    cases = ("all_on", "drop60", "drop20", "drop40")
    for i in range(repeat):
        shift = i % len(cases)
        for case in cases[shift:] + cases[:shift]:
            yield i + 1, case


def phase_bytes(n, online):
    """Independent small TLS record counts. No gap repair in this experiment."""
    # One status request to every frozen participant. Each reply is a signed empty list.
    status = (68 * n, 94 * online)
    if online < 3:
        return dict(status=status, check=(32 * online, 0), release=(0, 0))
    # The permit includes the roster. MessagePack adds two bytes beyond 15 entries.
    permit = 94 + online + (2 if online >= 16 else 0)
    return dict(status=status, check=(34 * online, 94 * online),
                release=(permit * online, 255 * online))


def check_attempt(row, cfg, weights, trace, order, block, case):
    n = len(weights)
    check(int(row["block"]) == block and int(row["dropout_pct"]) == RATES[case]
          and row["admission"] == "batch", "Unexpected attempt")
    check_round(row, 1, dict(cfg, cases=[case]), weights, trace, order=order)
    check(row["committed"] == row["recovered"], "Missing or unauthorized update")
    for phase, expected in phase_bytes(n, row["online"]).items():
        check((row[phase + "_down_B"], row[phase + "_up_B"]) == expected,
              f"Unexpected {phase} traffic")
    costs = ("check_ms", "release_ms", "answer_checks_ms", "combine_ms")
    if row["committed"] == "True":
        check(all(row[k] > 0 for k in (*costs, "synthesis_ms", "key_check_ms", "decryption_ms"))
              and row["status_ms"] + sum(row[k] for k in costs) <= row["recovery_ms"] + 1e-6,
              "Recovery timing")
    else:
        check(all(row[k] == 0 for k in costs), "Work after threshold stop")


def check_cohort(folder, cfg, n, source, tags, replay):
    sites = read_csv(folder / "sites.csv")
    check([int(s["client"]) for s in sites] == list(range(1, n+1)), "Unexpected roster")
    sizes = [(int(s["n_train"]), int(s["n_val"])) for s in sites]
    check(all(a >= 25 and b > 0 for a, b in sizes)
          and tuple(map(sum, zip(*sizes))) == (source["train"], source["validation"]), "Sample counts")
    rows = read_sessions(folder / "sessions.csv")
    check(len(rows) == cfg["repeat"] * len(RATES), "Incomplete schedule")
    trace = check_reference(folder, cfg, sizes, replay, rows[:1])
    weights = [a for a, _ in sizes]
    matched = ("before_model", "scale", "max_abs_before_clip", "training_tls_B",
               "preparation_tls_B", "submission_tls_B")
    for order, (row, (block, case)) in enumerate(zip(rows, schedule(cfg["repeat"]), strict=True), 1):
        tag = row["session_tag"]
        check(re.fullmatch("[0-9a-f]{24}", tag) and tag not in tags, "Session reuse")
        tags.add(tag)
        check_attempt(row, cfg, weights, trace, order, block, case)
        check(all(row[k] == rows[0][k] for k in matched), "Different inputs or pre-freeze traffic")
    setup, = read_csv(folder / "setup.csv")
    registration, duration = float(setup["registration_ms"]), float(setup["experiment_ms"])
    check(int(setup["clients"]) == n and int(setup["processes"]) == n + 1 and registration > 0
          and registration + sum(r["round_ms"] for r in rows) <= duration < math.inf, "Setup timing")
    return rows


def summarize(rows):
    """Keep the stop path separate. Only compare successful recoveries in the same block."""
    summary, pairs = [], []
    for n in sorted({int(r["clients"]) for r in rows}):
        cohort = [r for r in rows if int(r["clients"]) == n]
        baseline = {r["block"]: r for r in cohort if r["case"] == "all_on"}
        for case, pct in RATES.items():
            group = [r for r in cohort if r["case"] == case]
            first = group[0]
            commits = sum(r["committed"] == "True" for r in group)
            check(commits in (0, len(group)), "Inconsistent decisions under fixed disconnects")
            for field in ("round_tls_B", "recovery_tls_B"):
                check(all(r[field] == first[field] for r in group), f"Variable {field}")
            times = [r["recovery_ms"] for r in group]
            deltas, delta_bytes = [], ""
            if pct and commits:
                for row in group:
                    base = baseline[row["block"]]
                    delta = row["recovery_ms"] - base["recovery_ms"]
                    deltas.append(delta)
                    delta_bytes = row["recovery_tls_B"] - base["recovery_tls_B"]
                    pairs.append(dict(clients=n, dropout_pct=pct, block=row["block"],
                                      all_on_order=base["order"], dropout_order=row["order"],
                                      all_on_ms=base["recovery_ms"], dropout_ms=row["recovery_ms"],
                                      delta_ms=round(delta, 6),
                                      delta_tls_B=delta_bytes))
            summary.append(dict(
                clients=n, dropout_pct=pct, offline=first["post_offline"], online=first["online"],
                outcome=first["outcome"], attempts=len(group), commits=commits, commit_rate=commits/len(group),
                recovery_median_ms=round(median(times), 6) if commits else "",
                recovery_min_ms=min(times) if commits else "", recovery_max_ms=max(times) if commits else "",
                recovery_tls_B=first["recovery_tls_B"] if commits else "",
                paired_delta_median_ms=round(median(deltas), 6) if deltas else "",
                paired_delta_tls_B=delta_bytes,
                stop_median_ms="" if commits else round(median(times), 6),
                stop_tls_B="" if commits else first["recovery_tls_B"],
                attempt_median_ms=round(median(r["round_ms"] for r in group), 6),
                attempt_tls_B=first["round_tls_B"], accuracy=first["accuracy"]))
    return summary, pairs


def compute(root, *, published=False, replay=False):
    check((root / "finished.txt").read_text().strip() == "Complete", "Unfinished dropout grid")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    source = json.loads((CONFIGS / "sources.json").read_text(encoding="utf-8"))["BreastMNIST"]
    clients = cfg["clients"]
    expected = dict(dataset="BreastMNIST", data_sha256=source["sha256"], split="iid", seed=101,
                    reference_rounds=1, cases=list(RATES), dimension=16, proof_limit=31,
                    threshold=3, fault_budget=2, admission="batch", directory="compact",
                    clients_per_process=1, transport="TLS1.3/TCP/127.0.0.1")
    check(all(cfg[k] == v for k, v in expected.items()) and cfg["client_clipping"] is False
          and clients and len(set(clients)) == len(clients) and set(clients) <= {5, 10, 20}
          and 2 <= cfg["verify_workers"] <= 5 and cfg["timeout_ms"] >= 50
          and type(cfg["repeat"]) is int and cfg["repeat"] > 0, "Experiment design")
    if published:
        check(clients == [5, 10, 20] and cfg["repeat"] == 3 and cfg["verify_workers"] == 4
              and cfg["timeout_ms"] == 2000, "Published grid changed")
    rows, tags, hashes = [], set(), {}
    for n in clients:
        folder = root / str(n)
        rows.extend(check_cohort(folder, cfg, n, source, tags, replay))
        hashes[str(n)] = sha256((folder / "sessions.csv").read_bytes()).hexdigest()
    check(len({r["before_model"] for r in rows}) == 1, "Different starting heads")
    summary, pairs = summarize(rows)
    completed = [r for r in rows if r["committed"] == "True"]
    report = dict(status="PASS", groups=len(summary), attempts=len(rows), commits=len(completed),
                  threshold_stops=len(rows)-len(completed), paired_recoveries=len(pairs),
                  verified_uploads=sum(r["selected"] for r in rows),
                  coordinates_checked=sum(r["coordinates_checked"] for r in completed),
                  max_abs_error=max(r["max_abs_error"] for r in completed), sessions_sha256=hashes)
    return summary, pairs, report


def audit(root, *, published=False, replay=False):
    summary, pairs, report = compute(root, published=published, replay=replay)
    for name, records in (("summary.csv", summary), ("paired.csv", pairs)):
        if published or (root / name).exists():
            expected = [{k: str(v) for k, v in row.items()} for row in records]
            check(read_csv(root / name) == expected, f"Stale {name}")
    if published or (root / "audit.json").exists():
        check(json.loads((root / "audit.json").read_text(encoding="utf-8")) == report, "Stale audit")
    return summary, pairs, report


def export(folder, summary, pairs, report):
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / name).exists() for name in ("summary.csv", "paired.csv", "audit.json")):
        raise FileExistsError("Choose a directory without exported files")
    write_csv(folder / "summary.csv", summary)
    write_csv(folder / "paired.csv", pairs)
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=RESULTS / "dropout_grid")
    parser.add_argument("--replay", action="store_true", help="Replay plaintext training on public data")
    parser.add_argument("--export", type=Path, help="Write checked tables and audit to a directory")
    parser.add_argument("--plot", type=Path, help="Draw checked results in a new SVG")
    args = parser.parse_args()
    summary, pairs, report = audit(args.directory, replay=args.replay)
    if args.export:
        export(args.export, summary, pairs, report)
    if args.plot:
        from fedfe.analysis.dropout_grid_plot import draw

        draw(summary, args.plot)
    print(json.dumps(report, indent=2))
