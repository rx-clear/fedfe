"""Rebuild the BlockSys tables from the archived measurements, without modifying them."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from fedfe.paths import CONFIGS, RESULTS, ROOT

ARCHIVE = RESULTS / "blocksys"
TOOLS = Path(__file__).resolve().parent
# Each entry has a single source. Recomputed summaries exist only in the scratch directory.
SOURCES = {
    "attempts.csv": "review_crypto/attempts.csv",
    "attempt_coordinates.csv": "review_crypto/coordinates.csv",
    "paired.csv": "review/paired.csv",
    "review-audit.json": "review/audit_crypto_replay.json",
    "scale.csv": "review/summary.csv",
    "submissions.csv": "malicious/summary.csv",
    "dimension.csv": "dimension/summary/summary.csv",
    "delivery.csv": "delivery/summary/sessions.csv",
    "delivery-audit.json": "delivery/summary/audit.json",
    "delivery_coordinates.csv": "delivery/summary/coordinates.csv",
    "fixed_replay.csv": "fixed_replay.csv",
    "gate.json": "gate.json",
}
FIELDS = ("dataset", "seed", "case", "step", "provisional", "final", "oracle",
          "extra_uploads", "mae_provisional", "mae_final")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_export(data):
    expected = load(CONFIGS / "blocksys_tables.json")
    actual = {p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in data.iterdir()}
    if actual != expected:
        changed = [k for k in sorted(set(actual) | set(expected)) if actual.get(k) != expected.get(k)]
        raise ValueError(f"Manuscript data mismatch: {changed}")
    print(f"PASS {len(actual)} manuscript data files (normalized line endings)")


def project_rounds(review, output):
    """Select the paired arms and omit the common first round."""
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for name in load(review / "config.json")["datasets"]:
            with (review / name / "rounds.csv").open(encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    if int(row["step"]) > 1 and row["case"] in ("original", "reviewed"):
                        writer.writerow(row)


def compare_replay(reference, candidate):
    """Check every field, including rejected choices, on the same preceding models."""
    with reference.open(encoding="utf-8-sig", newline="") as left, \
            candidate.open(encoding="utf-8-sig", newline="") as right:
        a, b = csv.DictReader(left), csv.DictReader(right)
        if a.fieldnames != b.fieldnames:
            raise ValueError("Unexpected replay columns")
        for i, (x, y) in enumerate(zip(a, b, strict=True), 2):
            if None in x or None in y or None in x.values() or None in y.values():
                raise ValueError(f"Malformed row {i}")
            for k, v in x.items():
                if "_mae_" in k and v and y[k]:
                    same = isclose(float(v), float(y[k]), rel_tol=0, abs_tol=1e-11)
                else:
                    same = v == y[k]
                if not same:
                    raise ValueError(f"Replay differs at row {i}, column {k}")


def run_checks(root, replay, jobs):
    from experiments.compare_fixed31 import summarise
    from fedfe.analysis import cohort, cost, delivery, dimension, malicious, review, verify

    fixed = root / "b31_dynamic"
    verify.audit(fixed, RESULTS / "fixed")
    paired = summarise(fixed)
    target4 = paired[paired.target == 4]
    if (int(target4.old_rejected.sum()), int(target4.new_rejected.sum())) != (3636, 2260):
        raise ValueError("Fixed-31 migration totals changed")
    print("PASS fixed31")
    bad, rounds = root / "malicious", root / "review"
    trials = malicious.audit(bad, root / "malicious_crypto")
    if trials != load(ARCHIVE / "malicious/audit_with_crypto.json"):
        raise ValueError("Submission trial results differ from the archive")
    print("PASS malicious")
    stats = review.audit(rounds, bad, root / "review_crypto", replay=replay)
    original = load(ARCHIVE / SOURCES["review-audit.json"])
    if not original["replayed_without_fifth"] or stats != dict(original, replayed_without_fifth=replay):
        raise ValueError("Review differs from the published analysis")
    print("PASS review")
    cost.audit(root / "cost_micro", root / "cost_sessions", rounds, root / "cost_summary")
    print("PASS cost")
    for module, name in [(dimension, "dimension"), (cohort, "cohort")]:
        module.audit(root / name, root / name / "summary", replay=replay)
        print("PASS", name)
    delivery.audit(root / "delivery", root / "delivery/summary", previous=root / "cohort")
    print("PASS delivery")
    if replay:
        rerun = root / "replayed.csv"
        subprocess.run([sys.executable, "-m", "experiments.blocksys.replay_scales",
                        "--jobs", str(jobs), "--out", str(rerun)], check=True, cwd=ROOT)
        compare_replay(ARCHIVE / "fixed_replay.csv", rerun)
        print("PASS 4,410 paired inputs, all fixed-scale controls")


def audit(*, gate=False, replay=False, jobs=1, export=None):
    if not __debug__:
        raise RuntimeError("Use Python without -O for the paper checks.")
    if export is not None and (export.exists() or export.resolve().is_relative_to(RESULTS.resolve())):
        raise ValueError("Choose a new export directory outside results/")
    with TemporaryDirectory(prefix="fedfe-blocksys-") as tmp:
        root = shutil.copytree(ARCHIVE, Path(tmp) / "records")
        run_checks(root, replay, jobs)
        if gate:
            subprocess.run([sys.executable, "-m", "experiments.blocksys.check_gate"], cwd=ROOT, check=True)
        package = Path(tmp) / "paper"
        data = package / "data"
        data.mkdir(parents=True)
        for target, rel in SOURCES.items():
            shutil.copyfile(root / rel, data / target)
        project_rounds(root / "review", data / "rounds.csv")
        validate_export(data)
        for filename in ["check_results.py", "figures.py"]:
            shutil.copyfile(TOOLS / filename, package / filename)
        subprocess.run([sys.executable, "check_results.py"], check=True, cwd=package)
        print("PASS BlockSys tables and coordinate checks")
        if export is not None:
            shutil.copytree(package, export)
            print("Exported paper data and scripts:", export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", action="store_true", help="Enumerate decisions for 5 and 6 clients")
    parser.add_argument("--replay", action="store_true", help="Recompute inputs with the three cached medical datasets")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel workers for the optional fixed-scale replay")
    parser.add_argument("--export", type=Path, help="Write data and chart scripts to a new directory")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    audit(**vars(args))


if __name__ == "__main__":
    main()
