"""Compare full vs recipient-specific share directories on matched TLS training runs."""
import argparse
import csv
import json
from pathlib import Path

from fedfe.analysis import multiclient
from fedfe.analysis.analyse import check, read_sessions
from fedfe.analysis.directory_size import check_components
from fedfe.paths import RESULTS


def compare_round(full, compact, a, b):
    n = int(full["clients"])
    check(full["session_tag"] != compact["session_tag"], "Reused TLS session")
    for field in ("clients", "iteration", "case", "before_model", "after_model", "scale",
                  "max_abs_before_clip", "accepted_weight", "online", "resends", "accuracy",
                  "macro_f1", "training_tls_B", "submission_tls_B", "recovery_tls_B"):
        check(full[field] == compact[field], f"Unmatched {field}")
    for side in ("up", "down"):
        key = f"_{side}_app_B"
        check(a["packets" + key] == b["packets" + key], "Different packet lengths")
        check(full["preparation" + key] - compact["preparation" + key] ==
              a["directory" + key] - b["directory" + key], "Unexplained preparation difference")
        check(full["preparation_" + side + "_frames"] ==
              compact["preparation_" + side + "_frames"] == 3 * n, "Different framing")
    saved = full["round_tls_B"] - compact["round_tls_B"]
    check(saved == full["preparation_tls_B"] - compact["preparation_tls_B"], "Round difference")
    up = a["directory_up_app_B"] - b["directory_up_app_B"]
    down = a["directory_down_app_B"] - b["directory_down_app_B"]
    return dict(clients=n, iteration=full["iteration"], case=full["case"], online=full["online"],
                full_round_B=full["round_tls_B"], compact_round_B=compact["round_tls_B"],
                saved_B=saved, saved_pct=f"{100 * saved / full['round_tls_B']:.2f}",
                full_preparation_B=full["preparation_tls_B"], compact_preparation_B=compact["preparation_tls_B"],
                preparation_saved_pct=f"{100 * saved / full['preparation_tls_B']:.2f}",
                full_directory_down_app_B=a["directory_down_app_B"],
                compact_directory_down_app_B=b["directory_down_app_B"],
                full_manifest_down_app_B=a["manifest_down_app_B"],
                compact_manifest_down_app_B=b["manifest_down_app_B"],
                saved_up_app_B=up, saved_down_app_B=down, saved_tls_overhead_B=saved-up-down,
                packets_down_app_B=b["packets_down_app_B"], recovery_B=compact["recovery_tls_B"],
                full_preparation_ms=full["preparation_ms"], compact_preparation_ms=compact["preparation_ms"],
                full_round_ms=full["round_ms"], compact_round_ms=compact["round_ms"],
                resends=compact["resends"], accepted_weight=compact["accepted_weight"],
                accuracy=compact["accuracy"], max_abs_error=compact["max_abs_error"])


def compare(full, compact, *, replay=False):
    cfgs = []
    for root, mode in ((full, "full"), (compact, "compact")):
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        check(cfg.get("directory", "full") == mode, f"Expected {mode} directory")
        multiclient.audit(root, replay=replay, published=root == RESULTS / "multiclient")
        cfgs.append(cfg)
    for field in ("dataset", "data_sha256", "clients", "seed", "cases", "reference_rounds",
                  "timeout_ms", "verify_workers"):
        check(cfgs[0][field] == cfgs[1][field], f"Unmatched setting {field}")
    pairs = []
    for n in cfgs[0]["clients"]:
        folders = (full / str(n), compact / str(n))
        for name in ("sites.csv", "reference.csv"):
            check(multiclient.read_csv(folders[0] / name) == multiclient.read_csv(folders[1] / name),
                  f"Unmatched {name}")
        logs = [read_sessions(p / "rounds.csv") for p in folders]
        for a, b in zip(*logs, strict=True):
            pairs.append(compare_round(a, b, check_components(a, cfgs[0]), check_components(b, cfgs[1])))
    return pairs


def audit(root, *, replay=False):
    pairs = compare(RESULTS / "multiclient", root, replay=replay)
    repair = compare(root / "repair" / "full", root / "repair" / "compact", replay=replay)
    check(len(repair) == 1 and repair[0]["clients"] == 5 and repair[0]["case"] == "repair"
          and repair[0]["online"] == 3 and repair[0]["resends"] == 1, "Missing repair pair")
    rows = pairs + repair
    check(multiclient.read_csv(root / "comparison.csv") == [{k: str(v) for k, v in r.items()} for r in rows],
          "Stale directory comparison")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", type=Path)
    ap.add_argument("--compact", type=Path)
    ap.add_argument("--plot", type=Path, help="Draw a new comparison SVG")
    ap.add_argument("--export", type=Path, help="Write a new comparison CSV")
    ap.add_argument("--replay", action="store_true", help="Recompute reference models using local data")
    args = ap.parse_args()
    if bool(args.full) != bool(args.compact):
        ap.error("Specify both --full and --compact or neither")
    if args.full:
        rows = compare(args.full, args.compact, replay=args.replay)
    else:
        rows = audit(RESULTS / "directory", replay=args.replay)
    if args.export:
        with args.export.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if args.plot:
        from fedfe.analysis.multiclient_plot import draw_directory
        draw_directory(rows, args.plot)
    for row in rows:
        print(f"{row['clients']:2d} clients R{row['iteration']} {row['case']}: "
              f"{row['full_round_B']} -> {row['compact_round_B']} B ({row['saved_pct']}% saved)")
    print(f"PASS directory: {len(rows)} pairs")
