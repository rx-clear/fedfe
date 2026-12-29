"""Offline checks of public PF-FedFE sums, threshold decisions and model checkpoints."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory

from experiments import pf_fedfe as exp
from experiments.protocols import FIXTURES, digest, fixtures
from fedfe.analysis.analyse import check
from fedfe.analysis.convergence import DATASETS
from fedfe.analysis.pf_plot import render
from fedfe.analysis.scaling import read_csv, sizes, write_csv
from fedfe.paths import RESULTS

ARCHIVE = RESULTS / "pf_fedfe"
TRACE = RESULTS / "ciphertext" / "training" / "py_ecc" / "5" / "reference.csv"
METRICS = ("accuracy", "macro_f1", "mean_site_accuracy", "min_site_accuracy")
ABSENT = {"online": 0, "off1": 1, "off2": 2, "repair": 2, "stop": 3}
ARMS = ("reference", "candidate", "training")


def file_hash(p):
    return sha256(p.read_bytes()).hexdigest()


def read_arm(root, arm):
    folder = root / arm
    check((folder/"finished.txt").read_text().strip() == "Complete", "Incomplete arm")
    cfg = json.loads((folder/"config.json").read_text())
    check(cfg["arm"] == arm and cfg["fixture_sha256"] == file_hash(FIXTURES)
          and cfg["workers"] == (1 if arm == "training" else 3) and cfg["seed"] == 101
          and cfg["clients"] == 5 and cfg["transport"] == "in_process", "Experiment settings")
    libs = {"py-ecc", "pyblst"} if arm == "reference" else {"phe", "gmpy2", "pycryptodome"}
    check(set(cfg["versions"]) == libs | {"cryptography", "numpy"}, "Dependencies")
    return read_csv(folder/"raw.csv")


def timing(row):
    check(int(row["wall_ns"]) > 0 and int(row["cpu_ns"]) > 0, "Missing timing")


def check_gate(row, offset, tags):
    tag = row["tag"]
    check(re.fullmatch("[0-9a-f]{64}", tag) and tag not in tags, "Duplicate or invalid session")
    tags.add(tag)
    case = row["case"]
    off = ABSENT[case]
    live = sorted((offset+i) % 5+1 for i in range(5-off))
    check(row["live"] == " ".join(map(str, live)), "Response roster")
    ok = len(live) >= 3
    sent = len(live) if ok else 0
    # Context marker, frozen digest, roster, sender, seed, offline shares, signature.
    size = sent * (11+32+len(live)+1+32+off*(1+1+32)+64)
    check(int(row["responses"]) == sent and int(row["response_B"]) == size
          and int(row["recovered_seeds"]) == (off if ok else 0)
          and int(row["resends"]) == int(case == "repair"), "Unexpected release or missing shares")
    ns = int(row["recovery_ns"])
    check((0 < ns < int(row["wall_ns"])) if ok else ns == 0, "Recovery timing")


def integer_hash(fx):
    coords = [sum(fx["w"][j]*fx["q"][j][k] for j in range(5)) for k in range(fx["dim"])]
    return digest(coords)


def benchmark(root, tags):
    data = fixtures()
    ref = read_arm(root, "reference")
    raw = read_arm(root, "candidate")
    jobs = exp.plan()
    check(len(jobs) == len(ref) == 18 and len(raw) == 108, "Incomplete fixture grid")
    check(set(jobs) == {(ds, t) for ds in DATASETS for t in (1, 2, 3)}, "Study design")
    stats = []
    for index, (ds, t) in enumerate(jobs):
        r, fx = ref[index], data[ds]
        sig = integer_hash(fx)
        dim, w = fx["dim"], sum(fx["w"])
        check(int(r["trial"]) == t and r["dataset"] == ds and int(r["dim"]) == dim
              and int(r["weight"]) == w and r["sum_sha256"] == sig, "Original FedFE output")
        ct, proof = sizes(dim)
        check(int(r["proof_B"]) == 5*proof and int(r["vector_B"]) == 5*ct
              and int(r["key_checks"]) == 2 and r["accepted"] == "1 2 3 4 5", "Original checks")
        wall = float(r["wall_ms"])
        check(all(isfinite(float(r[k])) and float(r[k]) > 0 for k in
                  ("wall_ms", "cpu_ms", "generation_ms", "verification_ms", "decrypt_ms"))
              and float(r["decrypt_ms"]) < wall, "Original timing")
        stats.append((ds, dim, "FedFE", "online", wall, int(r["vector_B"]), None))
        width = 2047 // (62*w).bit_length()
        vector_bytes = 5*512*((dim+width-1)//width)
        cases = exp.order(ds, t)
        check(set(cases) == set(ABSENT) | {"Lepcat-packed"}, "Wrong cases")
        for pos, case in enumerate(cases, 1):
            a = raw[6*index+pos-1]
            check((a["dataset"], int(a["trial"]), int(a["position"]), a["case"]) == (ds, t, pos, case)
                  and int(a["dim"]) == dim and int(a["weight"]) == w and int(a["scale"]) == fx["scale"]
                  and int(a["vector_B"]) == vector_bytes, "Input, order or size")
            timing(a)
            if case == "stop":
                check(a["outcome"] == "stop" and int(a["coordinates"]) == 0
                      and a["sum_sha256"] == a["max_abs_error"] == "", "Output below threshold")
            else:
                check(a["outcome"] == "ok" and int(a["coordinates"]) == dim
                      and int(a["max_abs_error"]) == 0 and a["sum_sha256"] == sig, "Wrong PF sum")
            if case == "Lepcat-packed":
                check(all(a[k] == "" for k in ("tag", "live", "responses", "resends", "recovery_ns",
                                               "recovered_seeds", "response_B")), "Control release")
                mode, label, recovery = case, "online", None
            else:
                check_gate(a, DATASETS.index(ds)+t-1, tags)
                mode, label = "PF-FedFE", case
                recovery = int(a["recovery_ns"])/1e6 if case != "stop" else None
            stats.append((ds, dim, mode, label, int(a["wall_ns"])/1e6, vector_bytes, recovery))
    return stats


def summarize(stats, by_dataset):
    buckets = defaultdict(list)
    for ds, dim, mode, case, ms, length, recovery in stats:
        buckets[(ds if by_dataset else "all", dim, mode, case)].append((ms, length, recovery))
    out = []
    for (ds, dim, mode, case), rows in sorted(buckets.items()):
        times, sizes_B, recovered = zip(*rows, strict=True)
        check(len(rows) == (3 if by_dataset else 9) and len(set(sizes_B)) == 1, "Summary groups")
        out.append(dict(dataset=ds, dim=dim, method=mode, case=case, n=len(rows),
                        released=0 if case == "stop" else len(rows), median_ms=round(median(times), 4),
                        mean_ms=round(mean(times), 4), sd_ms=round(stdev(times), 4), vector_B=sizes_B[0],
                        recovery_median_ms="" if None in recovered else round(median(recovered), 4)))
    return out


def training(root, tags, replay):
    rows = read_arm(root, "training")
    trace = read_csv(TRACE)
    check(len(rows) == 50 and len(trace) == 51, "Missing training records")
    for t, r in enumerate(rows, 1):
        timing(r)
        check(int(r["step"]) == t and r["case"] == ("online", "off1", "off2", "repair")[(t-1) % 4]
              and r["before"] == trace[t-1]["model_hash"] and r["after"] == trace[t]["model_hash"]
              and all(float(r[k]) == float(trace[t][k]) for k in METRICS), "Model or score mismatch")
        check(int(r["weight"]) == 546 and int(r["scale"]) in (512, 256, 128, 64)
              and int(r["clipped"]) == 0 and 0 <= int(r["peak"]) <= 31 and int(r["vector_B"]) == 2560
              and re.fullmatch("[0-9a-f]{64}", r["sum_sha256"]), "Encoding or training payload")
        check_gate(r, t-1, tags)
    if replay:
        for r, ref in zip(rows, exp.training_trace(), strict=True):
            check(all(str(v) == r[k] for k, v in ref.items()), "Dataset replay mismatch")
    return rows


def audit(root=ARCHIVE, *, replay=False, export=False):
    check(not export or root.resolve() != ARCHIVE.resolve(), "Export into a new run")
    tags = set()
    stats = benchmark(root, tags)
    trace = training(root, tags, replay)
    pf = [s for s in stats if s[2] == "PF-FedFE"]
    good = [s for s in pf if s[3] != "stop"]
    paths = [f"{arm}/{name}" for arm in ARMS for name in ("config.json", "finished.txt", "raw.csv")]
    report = dict(status="PASS", original_sessions=sum(s[2] == "FedFE" for s in stats),
                  lepcat_controls=sum(s[2] == "Lepcat-packed" for s in stats),
                  pf_attempts=len(pf), released=len(good), threshold_stops=len(pf)-len(good),
                  coordinates=sum(s[1] for s in good), max_abs_error=0,
                  training_updates=len(trace), training_final_accuracy=float(trace[-1]["accuracy"]),
                  unique_pf_tags=len(tags), scope="public_in_process", range_check="local_only",
                  key_row_proof=False, tls=False, reference_trace_sha256=file_hash(TRACE),
                  sha256={name: file_hash(root/name) for name in paths})
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        summary = summarize(stats, False)
        write_csv(folder/"summary.csv", summary)
        (folder/"study.svg").write_text(render(summary, trace), encoding="utf-8")
        write_csv(folder/"by_dataset.csv", summarize(stats, True))
        (folder/"audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        for path in folder.iterdir():
            dst = root/path.name
            if export:
                dst.write_bytes(path.read_bytes())
            else:
                check(dst.read_bytes() == path.read_bytes(), "Stale "+path.name)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=ARCHIVE)
    p.add_argument("--export", action="store_true")
    p.add_argument("--replay", action="store_true", help="Recompute the 50 plaintext BreastMNIST updates")
    a = p.parse_args()
    print(json.dumps(audit(a.root, replay=a.replay, export=a.export), indent=2))
