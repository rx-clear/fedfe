"""Scaling design, real range-proof smoke test and offline replay."""
import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
import tempfile
import unittest

from fedfe.analysis.scaling import (
    audit, compute, fixture, read_csv, scenarios, schedule, sizes, summarize, write_csv,
)
from fedfe.paths import RESULTS, ROOT


class ScalingTests(unittest.TestCase):
    def test_single_axis_and_complete_design(self):
        axes = ([5, 1, 3], [5, 10], [16, 33])
        cases = scenarios(*axes)
        self.assertEqual(cases, [(5, 5, 16), (1, 5, 16), (3, 5, 16), (5, 10, 16), (5, 5, 33)])
        grid = scenarios(*axes, grid=True)
        self.assertEqual(len(grid), 12)
        self.assertEqual(len(set(grid)), len(grid))
        plans = list(schedule(cases, 3, 101))
        self.assertEqual(plans, list(schedule(cases, 3, 101)))
        first = []
        for trial in (1, 2, 3):
            order = [c for r, c in plans if r == trial]
            self.assertCountEqual(order, cases)
            first.append(order[0])
        self.assertEqual(len(set(first)), 3)

    def test_default_workload_preview_matches_archive(self):
        preview = subprocess.run([sys.executable, "-S", "-m", "fedfe", "scaling", "--plan"],
                                 cwd=ROOT, check=True, capture_output=True, text=True, timeout=30)
        plan = json.loads(preview.stdout)
        published = audit(RESULTS / "scaling")
        for key in ("scenarios", "trials", "inputs", "proof_checks", "coordinate_checks"):
            self.assertEqual(plan[key], published[key])

    def test_invalid_workloads(self):
        for bad in ([], [1, 1], [6], [0], [True], [1.0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scenarios(bad, [5], [16])
        for dataset, dimensions in (("unknown", [4]), ("BreastMNIST", [17]), ("MNIST", [161])):
            with self.assertRaises(ValueError):
                fixture(dataset, dimensions)
        with self.assertRaises(ValueError):
            list(schedule([(1, 5, 4)], 0, 101))

    def test_block_boundary_and_matched_baseline(self):
        self.assertEqual(sizes(32), (1536, 29792))
        self.assertEqual(sizes(33), (1584, 30816))
        rows = summarize({(1, 5, 4): [200, 100, 300], (2, 5, 4): [150, 100, 50],
                          (2, 10, 4): [200, 100, 400]})
        self.assertEqual(rows[1]["median_ms"], 100)
        self.assertEqual(rows[1]["speedup_vs_serial"], 2)
        self.assertEqual(rows[1]["clients_per_s"], 50)
        self.assertEqual(rows[1]["coordinates_per_s"], 200)
        self.assertEqual(rows[2]["speedup_vs_serial"], "")

    def test_small_live_grid_and_standard_library_audit(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "grid"
            cmd = [sys.executable, "-m", "fedfe", "scaling", "--out", str(out), "--workers",
                   "1", "2", "--clients", "2", "1", "--dimensions", "1", "--repeat", "1", "--grid"]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(audit(out)["trials"], 4)
            self.assertEqual(len(read_csv(out / "inputs.csv")), 2)
            records = read_csv(out / "raw.csv")
            self.assertEqual(len({r["batch_sha256"] for r in records}), 2)
            plot = out / "scaling.svg"
            offline = subprocess.run([sys.executable, "-S", "-m", "fedfe", "audit-scaling", str(out),
                                      "--plot", str(plot)],
                                     cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(offline.returncode, 0, offline.stderr)
            self.assertEqual(json.loads(offline.stdout)["proof_checks"], 6)
            self.assertIn("FedFE", plot.read_text(encoding="utf-8"))
            rerun = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(rerun.returncode, 2)
            self.assertEqual(records, read_csv(out / "raw.csv"))

    def test_published_snapshot_and_altered_records(self):
        original = RESULTS / "scaling"
        report = audit(original)
        self.assertEqual((report["scenarios"], report["trials"], report["inputs"]), (11, 33, 35))
        self.assertEqual((report["proof_checks"], report["coordinate_checks"]), (222, 1563))
        with tempfile.TemporaryDirectory() as root:
            folder = copytree(original, Path(root) / "snapshot")
            for filename, key, value in [
                ("raw.csv", "accepted", "0"), ("raw.csv", "elapsed_ms", "nan"),
                ("raw.csv", "batch_sha256", "1" * 64), ("raw.csv", "trial", "2"),
                ("raw.csv", "proof_B", "10"), ("inputs.csv", "fixture_row", "0"),
                ("inputs.csv", "sha256", "0" * 64),
            ]:
                with self.subTest(key=key):
                    path = folder / filename
                    saved = path.read_bytes()
                    rows = read_csv(path)
                    rows[0][key] = value
                    write_csv(path, rows)
                    with self.assertRaises(ValueError):
                        compute(folder)
                    path.write_bytes(saved)
            rows = read_csv(folder / "summary.csv")
            rows[0]["median_ms"] = "99999"
            write_csv(folder / "summary.csv", rows)
            with self.assertRaisesRegex(ValueError, "Summary"):
                audit(folder)
