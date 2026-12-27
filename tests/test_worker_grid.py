"""Training-derived proof benchmarks, matched comparisons and offline integrity checks."""
import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree as ET

from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.analysis.worker_grid import audit, summarize
from fedfe.paths import RESULTS, ROOT

ARCHIVE = RESULTS / "worker_grid"


class WorkerGridTests(unittest.TestCase):
    def test_capture_requires_full_acceptance(self):
        from experiments.multiclient import _RetainBatch
        from fedfe.crypto.verification import ProofVerifier

        def accepted(public, cipher, proof):
            return proof == b"ok"

        jobs = [(SimpleNamespace(client=i), b"payload", b"ok") for i in range(1, 6)]
        retain = _RetainBatch(ProofVerifier(accepted, 1, None))
        rejected = jobs[:-1] + [(jobs[-1][0], b"payload", b"invalid")]
        self.assertEqual(retain.check(rejected).accepted, (1, 2, 3, 4))
        self.assertIsNone(retain.batch)
        self.assertEqual(retain.check(iter(jobs)).accepted, (1, 2, 3, 4, 5))
        self.assertEqual(retain.batch, tuple(jobs))
        with self.assertRaisesRegex(RuntimeError, "exactly one batch"):
            retain.check(jobs)

    def test_median_wins_and_five_percent_boundary(self):
        rows, choices = summarize({
            (1, 5, 16): [212, 210, 211], (2, 5, 16): [102, 105, 108],
            (3, 5, 16): [100, 90, 110], (4, 5, 16): [110, 99, 100],
            (1, 20, 16): [106, 110, 99], (2, 20, 16): [100, 100, 101],
        })
        self.assertEqual([r["wins"] for r in rows], [0, 0, 2, 1, 1, 2])
        self.assertEqual([c["fastest_workers"] for c in choices], [3, 2])
        self.assertEqual([c["within_5pct_workers"] for c in choices], [2, 2])
        self.assertEqual(choices[0]["penalty_pct"], 5)
        self.assertEqual(choices[0]["speedup_vs_serial"], 2.11)
        self.assertEqual(rows[2]["sd_ms"], 10)

    def test_single_trial_without_serial_reference(self):
        rows, choices = summarize({(4, 5, 16): [100], (3, 5, 16): [100]})
        self.assertEqual(choices[0]["fastest_workers"], 3)
        self.assertEqual(choices[0]["wins"], 1)
        self.assertTrue(all(r["speedup_vs_serial"] == r["sd_ms"] == "" for r in rows))

    def test_plan_and_standard_library_audit(self):
        def run(*args):
            return subprocess.run([sys.executable, "-S", "-m", "fedfe", *args], cwd=ROOT,
                                  capture_output=True, text=True, timeout=30)

        plan = json.loads(run("worker-grid", "--plan").stdout)
        self.assertEqual(plan, dict(scenarios=15, trials=45, inputs=35, training_rounds=3,
                                    proof_checks=525, coordinate_checks=8400))
        report = audit(ARCHIVE, published=True)
        self.assertEqual(plan, {k: report[k] for k in plan})
        with tempfile.TemporaryDirectory() as tmp:
            plot = Path(tmp) / "timings.svg"
            result = run("audit-worker-grid", "--plot", str(plot))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), report)
            self.assertEqual(len(ET.parse(plot).findall("{*}circle")), 15)
            self.assertEqual(plot.read_bytes(), (ARCHIVE / "grid.svg").read_bytes())
            self.assertEqual(run("worker-grid", "--out", str(plot.parent)).returncode, 2)
        for args in (("--clients", "5", "5"), ("--workers", "6"), ("--repeat", "0")):
            self.assertEqual(run("worker-grid", "--plan", *args).returncode, 2)

    def test_archive_rejects_mismatched_records(self):
        edits = [
            ("inputs.csv", "session_tag", "mismatch"), ("inputs.csv", "sha256", "0" * 64),
            ("training/5/rounds.csv", "batch_sha256", "1" * 64),
            ("training/5/rounds.csv", "max_abs_error", "1"),
            ("raw.csv", "batch_sha256", "2" * 64), ("raw.csv", "accepted", "0"),
            ("raw.csv", "trial", "3"), ("raw.csv", "elapsed_ms", "nan"),
            ("summary.csv", "speedup_vs_serial", "99"), ("choices.csv", "fastest_workers", "0"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "grid"
            copytree(ARCHIVE, folder)
            for name, field, value in edits:
                with self.subTest(name=name, field=field):
                    path = folder / name
                    original = path.read_bytes()
                    rows = read_csv(path)
                    rows[0][field] = value
                    write_csv(path, rows)
                    with self.assertRaises(ValueError):
                        audit(folder)
                    path.write_bytes(original)
            rows = read_csv(folder / "raw.csv")
            write_csv(folder / "raw.csv", rows[:-1])
            with self.assertRaisesRegex(ValueError, "Incomplete measurement grid"):
                audit(folder)
