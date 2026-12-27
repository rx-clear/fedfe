"""Paired learning traces, time to target, byte accounting and reproducible exports."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from experiments.convergence import Payload
from fedfe.analysis.convergence import (
    METHODS, audit, check_dataset, availability, first_hit, payload_bytes, summarize,
)
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.baselines.comparison import params
from fedfe.core.backend import model
from fedfe.paths import RESULTS, ROOT
from fedfe.recovery.dropout import round_step

ARCHIVE = RESULTS / "convergence"


class ConvergenceTests(unittest.TestCase):
    def test_threshold_censoring_and_common_target(self):
        self.assertEqual(first_hit([8, 7, 9], 8), 0)
        self.assertEqual(first_hit([3, 6, 8], 8), 2)
        self.assertIsNone(first_hit([3, 6, 7], 8))
        cfg = dict(seeds=[101, 102], attempts=2, rates=[0])
        schedules, _ = availability(cfg)
        counts = {(s, 0, m): [1, 8, 9] for m in METHODS for s in cfg["seeds"]}
        counts[102, 0, "FedRep"] = [1, 2, 3]
        counts[101, 0, "FedRep"] = [9, 9, 9]
        totals = {key: (100, 200) for key in counts}
        rows, _ = summarize("MNIST", cfg, 10, counts, totals, schedules)
        avg, _, rep, _ = rows
        self.assertEqual((avg["target_pct"], avg["median_contact_if_reached"]), (90, 2))
        self.assertEqual((rep["initial_hits"], rep["reached"], rep["capped_mean_contacts"]), (1, 1, 1))
        self.assertEqual(rep["median_B_if_reached"], 0)

    def test_meter_preserves_updates_and_ignores_skips(self):
        rng = np.random.default_rng(1)
        sites = [(rng.random((6, 784), dtype=np.float32), rng.integers(10, size=6), None, None)
                 for _ in range(5)]
        h, states = model.initial(sites, "MNIST", 105)
        start = params(h, states, np.float32)
        groups = {m: start for m in METHODS}
        groups["Dynamic5"] = [(h, *p[1:]) for p in start]
        meter = Payload()
        weights = np.full(5, 6)
        skipped, _, _ = round_step(sites, groups, weights, [1, 1, 1, 0, 0], on_exchange=meter)
        self.assertIs(skipped, groups)
        self.assertFalse(any(meter.up.values()) or any(meter.down.values()))
        mask = [0, 1, 1, 1, 1]
        expected, _, _ = round_step(sites, groups, weights, mask)
        actual, _, _ = round_step(sites, groups, weights, mask, on_exchange=meter)
        for m in METHODS:
            self.assertEqual((meter.up[m], meter.down[m]), tuple(4*x for x in payload_bytes("MNIST", m)))
            for a, b in zip(expected[m], actual[m], strict=True):
                for x, y in zip(a, b, strict=True):
                    np.testing.assert_array_equal(x, y)
        self.assertEqual(payload_bytes("MNIST", "Dynamic5"), (161, 1281))
        self.assertEqual(payload_bytes("BreastMNIST", "Dynamic5"), (17, 129))

    def test_altered_counts_schedule_and_bytes(self):
        cfg = json.loads((ARCHIVE / "config.json").read_text())
        sched, _ = availability(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "data"
            shutil.copytree(ARCHIVE / "BreastMNIST", folder)
            path = folder / "correct.csv"
            rows = read_csv(path)
            skipped = next(i for i, r in enumerate(rows) if r["attempt"] != "0" and r["profile"] == "0")
            for i, field, value in ((skipped, "FedAvg", "0"), (1, "online", "11000"),
                                    (1, "peak", "32"), (1, "FedProx", "79"), (50, "Dynamic5", "1")):
                with self.subTest(field=field):
                    changed = rows.copy()
                    changed[i] = {**rows[i], field: value}
                    write_csv(path, changed)
                    with self.assertRaises(ValueError):
                        check_dataset(folder, "BreastMNIST", 50, 78, sched)
            write_csv(path, rows)
            path = folder / "payload.csv"
            totals = read_csv(path)
            totals[0]["up_B"] = "1"
            write_csv(path, totals)
            with self.assertRaisesRegex(ValueError, "payload"):
                check_dataset(folder, "BreastMNIST", 50, 78, sched)

    def test_offline_previews_and_exports(self):
        def cli(*args):
            return subprocess.run([sys.executable, "-m", "fedfe", *args], cwd=ROOT,
                                  capture_output=True, text=True, timeout=60)

        expected = json.loads(cli("convergence", "--plan").stdout)
        table, completion, _, report = audit(ARCHIVE, published=True)
        self.assertEqual((len(table), report["matched_endpoints"]), (168, 1440))
        self.assertEqual((report["runs"], report["contacts"]), (expected["runs"], expected["contacts"]))
        self.assertEqual([r["mean_commits"] for r in completion], [50, 46.9, 37.5, 25.7, 15.5, 8.4, 4.3])
        self.assertEqual(report["updates"], 45192)
        for args in (("--rates", "10"), ("--rates", "0", "0"), ("--attempts", "0")):
            self.assertEqual(cli("convergence", "--plan", *args).returncode, 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(cli("convergence", "--out", tmp).returncode, 2)
            result = cli("audit-convergence", "--export", tmp, "--plot", str(root/"curves.svg"),
                         "--by-rate", str(root/"by_rate.svg"))
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in ("summary.csv", "completion.csv", "curves.svg", "by_rate.svg", "audit.json"):
                self.assertEqual((root/name).read_bytes(), (ARCHIVE/name).read_bytes())
            self.assertNotEqual(cli("audit-convergence", "--export", tmp).returncode, 0)
