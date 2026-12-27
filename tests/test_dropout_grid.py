"""Threshold behavior, matched attempts and offline verification of the TLS dropout grid."""
import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
import tempfile
import unittest

from fedfe.analysis.dropout_grid import RATES, audit, compute, phase_bytes, schedule
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.paths import RESULTS, ROOT

ARCHIVE = RESULTS / "dropout_grid"


class DropoutGridTests(unittest.TestCase):
    def test_rosters_and_rotating_design(self):
        from fedfe.recovery.session import case_parameters

        for n in (5, 10, 20):
            for case, rate in RATES.items():
                self.assertEqual(case_parameters(case, n), (n, n*rate//100, 0, 0))
        plan = list(schedule(4))
        for b in range(1, 5):
            self.assertCountEqual([c for block, c in plan if block == b], RATES.keys())
        for i in range(4):
            self.assertCountEqual([c for _, c in plan[i::4]], RATES.keys())
        with self.assertRaises(ValueError):
            list(schedule(0))

    def test_release_roster_encoding_and_stop(self):
        self.assertEqual(phase_bytes(20, 16)["release"], (16 * 112, 16 * 255))
        self.assertEqual(phase_bytes(20, 12)["release"], (12 * 106, 12 * 255))
        self.assertEqual(phase_bytes(5, 2), dict(status=(340, 188), check=(64, 0), release=(0, 0)))
        self.assertEqual(phase_bytes(5, 3)["release"], (291, 765))

    def test_published_outcomes_and_pairs(self):
        rows, pairs, report = audit(ARCHIVE, published=True)
        self.assertEqual((report["groups"], report["attempts"], report["commits"],
                          report["threshold_stops"], report["verified_uploads"],
                          report["coordinates_checked"], report["max_abs_error"]),
                         (12, 36, 33, 3, 420, 528, 0))
        self.assertEqual(len(pairs), 24)
        for r in rows:
            if (r["clients"], r["dropout_pct"]) == (5, 60):
                self.assertEqual((r["commits"], r["online"], r["stop_tls_B"]), (0, 2, 592))
                self.assertEqual(r["recovery_median_ms"], "")
                self.assertEqual(r["paired_delta_tls_B"], "")
                self.assertEqual(r["accuracy"], "")
            else:
                self.assertEqual(r["commit_rate"], 1)
                self.assertGreater(r["recovery_median_ms"], 0)
                self.assertEqual(r["stop_tls_B"], "")
        self.assertTrue(all(p["delta_tls_B"] < 0 for p in pairs))
        self.assertFalse(any((p["clients"], p["dropout_pct"]) == (5, 60) for p in pairs))

    def test_no_dependencies_for_plan_audit_or_export(self):
        def run(*args):
            return subprocess.run([sys.executable, "-S", "-m", "fedfe", *args], cwd=ROOT,
                                  capture_output=True, text=True, timeout=30)

        plan = json.loads(run("dropout-grid", "--plan").stdout)
        self.assertEqual((plan["attempts"], plan["expected_stops"], plan["uploads"]), (36, 3, 420))
        for args in (("--clients", "10", "10"), ("--repeat", "0"), ("--timeout-ms", "1")):
            self.assertEqual(run("dropout-grid", "--plan", *args).returncode, 2)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(run("dropout-grid", "--out", tmp).returncode, 2)
            result = run("audit-dropout-grid", "--plot", str(folder / "grid.svg"), "--export", tmp)
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in ("grid.svg", "summary.csv", "paired.csv", "audit.json"):
                self.assertEqual((folder / name).read_bytes(), (ARCHIVE / name).read_bytes())
            self.assertNotEqual(run("audit-dropout-grid", "--export", tmp).returncode, 0)

    def test_raw_records_rejected_before_comparing_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "grid"
            copytree(ARCHIVE, folder)
            path = folder / "5" / "sessions.csv"
            rows = read_csv(path)
            stop = next(i for i, r in enumerate(rows) if r["committed"] == "False")
            edits = ((stop, "committed", "True"), (stop, "after_model", rows[0]["after_model"]),
                     (stop, "accepted_weight", "546"), (stop, "accuracy", "0.0"),
                     (stop, "decryption_ms", "0"), (stop, "release_down_B", "100"),
                     (stop, "answer_checks_ms", "1"), (0, "online", "4"),
                     (0, "max_abs_error", "1"), (0, "recovery_ms", "nan"),
                     (0, "dropout_pct", "20"), (0, "session_tag", rows[1]["session_tag"]))
            for i, field, value in edits:
                with self.subTest(field=field):
                    edited = rows.copy()
                    edited[i] = {**rows[i], field: value}
                    write_csv(path, edited)
                    with self.assertRaises(ValueError):
                        compute(folder)
            write_csv(path, rows[:-1])
            with self.assertRaisesRegex(ValueError, "Incomplete schedule"):
                compute(folder)
            write_csv(path, rows)
            for name in ("summary.csv", "paired.csv"):
                path = folder / name
                original = path.read_bytes()
                write_csv(path, read_csv(path)[:-1])
                with self.assertRaisesRegex(ValueError, "Stale"):
                    audit(folder)
                path.write_bytes(original)
