"""Rebuild matched integer, cross-verification and TLS comparisons without crypto dependencies."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory

from experiments.matched import INTEGER_MODES, tls_plan
from experiments.protocols import FIXTURES, fixtures, digest
from fedfe.analysis.analyse import check, check_session, collect, read_sessions
from fedfe.analysis.convergence import DATASETS
from fedfe.analysis.matched_plot import render
from fedfe.analysis.scaling import read_csv, sizes, write_csv
from fedfe.paths import RESULTS

ARCHIVE = RESULTS / "matched"
ENGINES = ("py_ecc", "pyblst")
COSTS = ("generation_ms", "verification_ms", "decrypt_ms")
MISSING = {"HybridAlpha": "encoded_only", "CryptoFE": "not_reproduced"}


def positive(row, names):
    for key in names:
        value = float(row[key])
        check(isfinite(value) and value > 0, f"Bad timing for {key}")


def fingerprint(s):
    check(len(s) == 64 and bytes.fromhex(s).hex() == s, "Bad fingerprint")


def vector_bytes(mode, dim, mass):
    if mode == "FedFE":
        return 5*sizes(dim)[0]
    if mode in ("Masking", "NoEnc"):
        return 5*4*dim
    width = 2047 // (62*mass).bit_length()
    return 5*512*((dim+width-1)//width)


def local(root):
    raw = read_csv(root / "local" / "sums.csv")
    data = fixtures()
    expected = {}
    for ds in DATASETS:
        fx = data[ds]
        values = tuple(sum(w*q for w, q in zip(fx["w"], col, strict=True))
                       for col in zip(*fx["q"], strict=True))
        expected[ds] = digest(values)
    pending = {}
    for ds in DATASETS:
        for trial in range(1, 4):
            order = list(INTEGER_MODES)
            Random(f"matched/{ds}/{trial}").shuffle(order)
            for pos, mode in enumerate(order, 1):
                pending[ds, trial, pos] = mode
    groups = defaultdict(list)
    for row in raw:
        ds, mode = row["dataset"], row["mode"]
        key = ds, int(row["trial"]), int(row["position"])
        check(pending.pop(key, None) == mode, "Unexpected or duplicate local observation")
        fx = data[ds]
        dim, mass = fx["dim"], sum(fx["w"])
        check(int(row["dim"]) == dim and int(row["clients"]) == 5 and int(row["weight"]) == mass
              and row["sum_sha256"] == expected[ds], "Different input or weighted output")
        check(int(row["vector_B"]) == vector_bytes(mode, dim, mass), "Update length")
        positive(row, ("wall_ms", "cpu_ms"))
        if mode == "FedFE":
            check(row["accepted"] == "1 2 3 4 5" and row["key_checks"] == "2", "FedFE validation")
            positive(row, COSTS)
            check(int(row["proof_B"]) == 5*sizes(dim)[1], "FedFE proof size")
            check(sum(float(row[k]) for k in COSTS) <= float(row["wall_ms"]), "Overlapping local breakdown")
        else:
            check(all(row[k] == "" for k in (*COSTS, "proof_B", "accepted", "key_checks")), "Wrong scope")
        groups[ds, mode].append(row)
    check(not pending, "Missing local observations")
    summary = []
    for ds in DATASETS:
        for mode in (*INTEGER_MODES, *MISSING):
            samples = groups[ds, mode]
            stats = {}
            for k in ("wall_ms", "cpu_ms", *COSTS):
                values = [float(r[k]) for r in samples if r[k]]
                stats["median_"+k] = round(median(values), 6) if values else ""
            scope = MISSING.get(mode, "integer")
            summary.append(dict(dataset=ds, dim=data[ds]["dim"], mode=mode, output=scope, n=len(samples),
                                **stats, vector_B=samples[0]["vector_B"] if samples else "",
                                proof_B=samples[0]["proof_B"] if samples else ""))
    return raw, summary


def by_dimension(raw):
    """Median of the individual observations, including per-trial phase shares."""
    rows = []
    for dim in (16, 160):
        for mode in INTEGER_MODES:
            trials = [r for r in raw if int(r["dim"]) == dim and r["mode"] == mode]
            check(len(trials) == 9, "Missing observations at a given dimension")
            values = dict(dim=dim, mode=mode, n=len(trials))
            for k in ("wall_ms", "cpu_ms", *COSTS):
                times = [float(r[k]) for r in trials if r[k]]
                values["median_"+k] = round(median(times), 6) if times else ""
            for k in COSTS:
                fractions = [100*float(r[k])/float(r["wall_ms"]) for r in trials if r[k]]
                values["median_"+k[:-3]+"_pct"] = round(median(fractions), 4) if fractions else ""
            rows.append(values)
    return rows


def proofs(root):
    raw = read_csv(root / "proof" / "proofs.csv")
    data = fixtures()
    groups = defaultdict(dict)
    for row in raw:
        ds, engine = row["dataset"], row["producer"]
        check(ds in DATASETS and engine in ENGINES and engine not in groups[ds], "Duplicate proof trial")
        dim = data[ds]["dim"]
        check(int(row["dim"]) == dim and (int(row["ciphertext_B"]), int(row["proof_B"])) == sizes(dim),
              "Changed proof format")
        for field in ("ciphertext_sha256", "proof_sha256"):
            fingerprint(row[field])
        positive(row, ("generation_ms", "generation_cpu_ms", "py_ecc_ms", "py_ecc_cpu_ms",
                       "pyblst_ms", "pyblst_cpu_ms"))
        check(row["py_ecc_accepted"] == row["pyblst_accepted"] == "True", "Failed interoperability")
        groups[ds][engine] = row
    comparison = []
    for ds in DATASETS:
        check(set(groups[ds]) == set(ENGINES), "Missing proof engine")
        ref, native = (groups[ds][s] for s in ENGINES)
        check(ref["ciphertext_sha256"] == native["ciphertext_sha256"]
              and ref["proof_sha256"] != native["proof_sha256"], "Unmatched statement or duplicate proof")
        a, b = float(ref["generation_ms"]), float(native["generation_ms"])
        v, w = (median(float(row[s+"_ms"]) for row in (ref, native)) for s in ENGINES)
        ratios = [float(row["py_ecc_ms"])/float(row["pyblst_ms"]) for row in (ref, native)]
        comparison.append(dict(dataset=ds, dim=int(ref["dim"]), ciphertext_B=ref["ciphertext_B"],
                               proof_B=ref["proof_B"], reference_generate_ms=round(a, 6),
                               native_generate_ms=round(b, 6), generation_ratio=round(a/b, 4),
                               reference_verify_ms=round(v, 6), native_verify_ms=round(w, 6),
                               median_paired_verify_ratio=round(median(ratios), 4)))
    return comparison


def sessions(root):
    rows = read_sessions(root / "tls" / "raw.csv")
    data = fixtures()
    pairs = defaultdict(dict)
    seen = set()
    for order, (row, spec) in enumerate(zip(rows, tls_plan(), strict=True), 1):
        ds, trial, engine = spec
        check((row["dataset"], row["iteration"], row["engine"]) == spec and row["order"] == order
              and row["case"] == "all5" and row["mode"] == "end_to_end", "TLS plan changed")
        tag = row["session_tag"]
        check(len(tag) == 24 and tag not in seen, "Duplicate TLS session")
        seen.add(tag)
        fx = data[ds]
        check_session(row, (5, 0, 0, 0), fx["dim"], fx["w"], True, 5)
        keys = ("preparation_ms", "upload_ms", "verification_and_freeze_ms", "recovery_ms",
                "synthesis_ms", "key_check_ms", "decryption_ms")
        positive(row, (*keys, "proof_verification_ms", "session_ms"))
        check(sum(row[k] for k in keys) <= row["session_ms"] + .01, "Inconsistent TLS durations")
        pairs[ds, trial][engine] = row
    summary = []
    for (ds, trial), observations in pairs.items():
        left, right = (observations[engine] for engine in ENGINES)
        for k in ("ct_per_client_B", "proof_per_client_B", "accepted_weight", "coordinates_checked"):
            check(left[k] == right[k], "Unmatched TLS transcripts")
        summary.append(dict(dataset=ds, trial=trial, dim=right["dim"],
                            first_engine=min(ENGINES, key=lambda e: observations[e]["order"]),
                            reference_ms=left["session_ms"], native_ms=right["session_ms"],
                            speedup=round(left["session_ms"]/right["session_ms"], 4),
                            reduction_pct=round(100*(1-right["session_ms"]/left["session_ms"]), 4),
                            reference_verify_ms=left["proof_verification_ms"],
                            native_verify_ms=right["proof_verification_ms"],
                            native_decryption_ms=right["decryption_ms"],
                            reference_tls_B=left["measured_phases_tls_B"],
                            native_tls_B=right["measured_phases_tls_B"],
                            ct_per_client_B=right["ct_per_client_B"], proof_per_client_B=right["proof_per_client_B"]))
    return rows, summary


def recovery(root):
    cfg, rows = collect(root / "recovery")
    check(cfg["proof_backend"] == "pyblst" and cfg["full"] and cfg["verify_workers"] == 2
          and cfg["cases"] == ["off2_gap1"] and cfg["datasets"] == ["BreastMNIST"]
          and cfg["cases_definition"]["off2_gap1"] == [5, 2, 1, 0] and cfg["warmup"] == 0
          and cfg["repeat"] == 1 and len(rows) == 1, "Unmatched recovery case")
    return rows[0]


def training(root):
    from fedfe.analysis import multiclient

    folder = root / "training"
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    check(cfg["proof_backend"] == "pyblst" and cfg["clients"] == [5] and cfg["verify_workers"] == 4
          and cfg["seed"] == 101 and cfg["dataset"] == "BreastMNIST" and cfg["admission"] == "batch"
          and cfg["directory"] == "full" and cfg["cases"] == ["all_on", "drop20"]
          and cfg["reference_rounds"] == 50, "Unexpected encrypted training configuration")
    multiclient.audit(folder)
    original = RESULTS / "multiclient" / "5"
    check(read_csv(folder / "5" / "sites.csv") == read_csv(original / "sites.csv"), "Different training splits")
    rows = read_sessions(folder / "5" / "rounds.csv")
    prior = read_sessions(original / "rounds.csv")
    summary = []
    for a, b in zip(prior, rows, strict=True):
        for k in ("before_model", "after_model", "scale", "accepted_weight", "case", *multiclient.METRICS):
            check(a[k] == b[k], f"Encrypted training differs from archived round: {k}")
        summary.append(dict(iteration=b["iteration"], case=b["case"], responders=b["responders"],
                            accepted_weight=b["accepted_weight"], accuracy=b["accuracy"],
                            after_model=b["after_model"], matched_historical=True, max_abs_error=b["max_abs_error"]))
    return summary


def audit(root=ARCHIVE, *, export=False):
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    check(cfg["fixture_sha256"] == sha256(FIXTURES.read_bytes()).hexdigest()
          and cfg["clients"] == cfg["tls_verify_workers"] == 5 and cfg["integer_range"] == [-31, 31]
          and cfg["block_width"] == 32 and cfg["local_repeats"] == 3 and cfg["proof_client"] == 1
          and 1 <= cfg["workers"] <= 8 and cfg["versions"]["pyblst"] == "0.3.15", "Unexpected configuration")
    raw, summary = local(root)
    paired = proofs(root)
    tls, sessions_table = sessions(root)
    extra = recovery(root)
    paths = ["config.json", "local/sums.csv", "proof/proofs.csv", "tls/raw.csv",
             "recovery/config.json", "recovery/finished.txt", "recovery/raw.csv"]
    train_rows = []
    if (root / "training").exists() or root.resolve() == ARCHIVE.resolve():
        train_rows = training(root)
        paths += ["training/config.json", "training/finished.txt"]
        paths += ["training/5/"+f+".csv" for f in ("sites", "setup", "rounds", "reference")]
    report = dict(status="PASS", training_rounds=len(train_rows), local_sums=len(raw),
                  integer_coordinates=sum(int(r["dim"]) for r in raw),
                  proof_packets=2*len(paired), proof_checks=4*len(paired), tls_sessions=len(tls),
                  tls_coordinates=sum(r["coordinates_checked"] for r in tls),
                  recovery_sessions=1, recovery_coordinates=extra["coordinates_checked"],
                  recovery_resends=extra["resends"], max_abs_error=max(r["max_abs_error"] for r in [*tls, extra]),
                  sha256={p: sha256((root/p).read_bytes()).hexdigest() for p in paths})
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        if train_rows:
            write_csv(dest / "training_check.csv", train_rows)
        write_csv(dest / "summary.csv", summary)
        write_csv(dest / "by_dimension.csv", by_dimension(raw))
        write_csv(dest / "proof_comparison.csv", paired)
        write_csv(dest / "tls_pairs.csv", sessions_table)
        (dest / "timing.svg").write_text(render(tls), encoding="utf-8")
        (dest / "audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        for p in dest.iterdir():
            target = root / p.name
            if export:
                check(root.resolve() != ARCHIVE.resolve(), "Use a fresh experiment directory")
                target.write_bytes(p.read_bytes())
            else:
                check(target.read_bytes() == p.read_bytes(), f"Published {p.name} changed")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ARCHIVE)
    p.add_argument("--export", action="store_true", help="Generate reports in a new experiment directory")
    args = p.parse_args()
    print(json.dumps(audit(args.root, export=args.export), indent=2))
