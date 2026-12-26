"""Recheck the two-round WDBC comparison and independent BreastMNIST TLS runs."""
import argparse
import csv
import json
import math
from pathlib import Path

from fedfe.analysis.analyse import check, collect, compare_traffic
from fedfe.paths import RESULTS


def read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paired_rounds(folder):
    # Accept either the published snapshot or one fresh CLI output under paired/.
    if not (folder / "setup.csv").exists():
        candidates = list(folder.glob("*_crypto"))
        check(len(candidates) == 1, "Expected a single WDBC run under paired/")
        folder = candidates[0]
    check((folder / "FINISHED.txt").is_file(), "Unfinished WDBC run")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    args = config["args"]
    check(args["compare_verification"] is True and args["verify_workers"] == 5 and
          args["case"] == "fault" and args["seed"] == 1 and args["rounds"] == 2 and
          args["quantization"] == "dynamic" and not config["client_clipping"], "Experiment mode")
    setup, = read(folder, "setup.csv")
    check((setup["dataset"], setup["split"], setup["seed"], setup["dimension"])
          == ("WDBC", "iid", "1", "16"), "WDBC fixture")
    status, = read(folder, "crypto_status.csv")
    check(status["status"] == "completed" and
          status["completed_rounds"] == status["requested_rounds"] == "2", "Incomplete run")
    rounds = read(folder, "crypto_rounds.csv")
    check(len(rounds) == 2 and rounds[0]["commit_digest"] == rounds[1]["parent_digest"],
          "Round linkage")
    quantization = read(folder, "quantization.csv")
    check(len(quantization) == 2, "Missing preflight data")
    for i, row in enumerate(rounds, 1):
        check(all(row[k] == v for k, v in quantization[i - 1].items()), "Preflight mismatch")
        accepted = "1 2 3 4 5" if i == 1 else "1 2 3 4"
        check(row["round"] == str(i) and row["case"] == ("clean" if i == 1 else "fault"),
              "Round order")
        check(row["proof_checked_ids"] == "1 2 3 4 5" and
              row["proof_accepted_ids"] == row["accepted"] == accepted, "Proof roster")
        check(row["verify_workers"] == "5" and
              row["proof_order"] == ("serial,parallel" if i == 1 else "parallel,serial"),
              "Execution order")
        serial, parallel = float(row["proof_serial_ms"]), float(row["proof_verification_ms"])
        check(0 < serial < math.inf and
              0 < parallel <= 1000 * float(row["R2 验收与冻结"]) < math.inf and
              math.isclose(float(row["proof_speedup"]), serial / parallel), "Proof timing")
        check(row["scale"] == ("128" if i == 1 else "256") and row["limit"] == "31" and
              row["clipped_coordinates"] == "0" and row["quantization"] == "dynamic",
              "Quantization profile")
        check(row["key_rows_verified"] == "2" and row["equal_coordinates"] == "16" and
              row["max_abs_error"] == "0", "Aggregate consistency")
        weights = list(map(int, row["sample_weights"].split()))
        effective = list(map(int, row["effective_weights"].split()))
        check(len(weights) == 5 and min(weights) > 0 and
              effective == (weights if i == 1 else weights[:4] + [0]) and
              sum(effective) == int(row["weight_sum"]), "Aggregate weights")
    fault = rounds[1]
    check(fault["rejected_bad_proof"] == "5" and fault["offline_after_accept"] == "4"
          and fault["responders"] == "1 2 3" and fault["retransmits"] == "1", "Fault recovery")
    coords = read(folder, "crypto_coordinates.csv")
    check(len(coords) == 32 and {(int(r["round"]), int(r["coordinate"])) for r in coords}
          == {(i, j) for i in (1, 2) for j in range(1, 17)}, "Coordinate coverage")
    check(all(int(r["clear_integer"]) == int(r["decrypted_integer"]) and r["abs_error"] == "0"
              for r in coords), "Coordinate mismatch")
    return rounds


def audit(root):
    rounds = paired_rounds(root / "paired")
    sessions = []
    for name, workers, cases in (("serial", 1, {"off2"}),
                                 ("parallel", 5, {"off2", "clr1", "four_off1_gap1"})):
        cfg, rows = collect(root / name)
        check(cfg["full"] and cfg["datasets"] == ["BreastMNIST"] and
              cfg["verify_workers"] == workers and cfg["repeat"] == 1 and cfg["warmup"] == 0
              and set(cfg["cases"]) == cases, "TLS verification configuration")
        sessions.extend(rows)
    check(len({r["session_tag"] for r in sessions}) == 4, "TLS session reuse")
    serial, parallel = [r for r in sessions if r["case"] == "off2"]
    for field in ("accepted_weight", "measured_phases_tls_B", "recovery_tls_B", "submission_tls_B"):
        check(serial[field] == parallel[field], "TLS baseline mismatch: " + field)
    traffic, = compare_traffic(sessions)
    check(traffic["delta_measured_phases_tls_B"] == 193, "One cached retransmission")
    serial_ms = sum(float(r["proof_serial_ms"]) for r in rounds)
    parallel_ms = sum(float(r["proof_verification_ms"]) for r in rounds)
    return dict(
        status="PASS", paired_rounds=len(rounds),
        proof_speedups=[round(float(r["proof_speedup"]), 4) for r in rounds],
        serial_ms=round(serial_ms, 3), parallel_ms=round(parallel_ms, 3),
        combined_speedup=round(serial_ms / parallel_ms, 4),
        tls_sessions=len(sessions),
        tls_verified_coordinates=sum(r["coordinates_checked"] for r in sessions),
        tls_off2_bytes=serial["measured_phases_tls_B"],
        retransmission_extra_bytes=traffic["delta_measured_phases_tls_B"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=RESULTS / "verification")
    print(json.dumps(audit(parser.parse_args().directory), indent=2))
