"""Paired stopping rules, measured payloads and repeatable offline summaries."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from experiments.fixed_updates import simulate
from fedfe.analysis.convergence import METHODS
from fedfe.analysis.fixed_updates import (
    ARCHIVE, audit, check_trace, export, paired, read_endpoints, schedules,
)
from fedfe.analysis.fixed_updates_plot import draw
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.paths import ROOT


class FixedUpdatesTests(unittest.TestCase):
    def test_retries_and_quorum_without_data(self):
        cfg = json.loads((ARCHIVE / "40" / "config.json").read_text())
        paths, budget = schedules(cfg, published=True)
        self.assertEqual(sum(r["attempts_to_target"] for r in budget), 1553)
        self.assertEqual(sum(r["commits_at_budget"] for r in budget), 155)
        for r in budget:
            links = paths[r["seed"]][1]
            self.assertEqual(sum(bool(x) for x in links[:-1]), 49)
            self.assertGreaterEqual(links[-1], 4)
            self.assertEqual(sum(r[f"client_{i}_updates"] for i in range(1, 6)), sum(links))
        with self.assertRaisesRegex(ValueError, "cap"):
            schedules(dict(cfg, cap=50))
        with self.assertRaises(ValueError):
            schedules(dict(cfg, no_clipping=False))
        with self.assertRaises(ValueError):
            schedules(dict(cfg, seeds=[101, 101]))

    def test_no_outages_and_stopping_cap(self):
        from unittest.mock import patch
        import numpy as np
        from fedfe.baselines.comparison import params
        from fedfe.core.backend import model

        rng = np.random.default_rng(13)
        sites = []
        for _ in range(5):
            x, y = rng.random((8, 784), dtype=np.float32), np.arange(8)
            sites.append((x, y, x, y))
        h, states = model.initial(sites, "MNIST", 101)
        groups = {m: params(h, states, np.float32) for m in METHODS}
        groups["Dynamic5"] = [(h, *state) for state in states]
        with patch("experiments.droptrain.initialize", return_value=(sites, groups, np.full(5, 8))):
            trace, scores = simulate("MNIST", 101, 0, 3, 3)
            self.assertEqual([r["commits"] for r in trace], [1, 2, 3])
            self.assertEqual(len(scores), 8)
            for m in METHODS:
                a, b = [dict(r) for r in scores if r["method"] == m]
                self.assertEqual((a.pop("endpoint"), b.pop("endpoint")), ("contacts", "updates"))
                self.assertEqual(a, b)
            with self.assertRaisesRegex(RuntimeError, "cap"):
                simulate("MNIST", 101, 40, 3, 3)

    def test_bad_time_mask_score_and_payload(self):
        study = ARCHIVE / "20"
        cfg = json.loads((study / "config.json").read_text())
        paths, _ = schedules(cfg)
        ds = "BreastMNIST"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / ds
            shutil.copytree(study / ds, folder)
            trace = folder / "rounds.csv"
            rows = read_csv(trace)
            for field in ("attempt", "online", "commits", "profile"):
                with self.subTest(field=field):
                    changed = rows.copy()
                    changed[0] = {**changed[0], field: "99"}
                    write_csv(trace, changed)
                    with self.assertRaises(ValueError):
                        check_trace(folder, paths)
            write_csv(trace, rows[:-1])
            with self.assertRaisesRegex(ValueError, "stopping"):
                check_trace(folder, paths)
            data = folder / "endpoints.csv"
            records = read_csv(data)
            for field in ("attempts", "up_B", "assigned", "common_correct", "commits", "method"):
                with self.subTest(field=field):
                    changed = records.copy()
                    changed[0] = {**changed[0], field: "-1"}
                    write_csv(data, changed)
                    with self.assertRaises(ValueError):
                        read_endpoints(folder, ds, paths, 50)
            for changed in (records[:-1], records+[records[0]]):
                write_csv(data, changed)
                with self.assertRaises(ValueError):
                    read_endpoints(folder, ds, paths, 50)

    def test_pairing_and_dry_run(self):
        self.assertEqual(paired([1])["ci95_high_pp"], "")
        self.assertEqual(paired([2, 2])["ci95_low_pp"], 2)
        self.assertEqual(paired([2, 0, -1])["ties"], 1)

        def plan(*args):
            return subprocess.run([sys.executable, "-S", "-m", "fedfe", "fixed-updates", "--plan", *args],
                                  cwd=ROOT, text=True, capture_output=True, timeout=30)

        self.assertEqual(json.loads(plan().stdout)["updates"], 12000)
        for args in (("--cap", "49"), ("--target", "0"), ("--seeds", "101", "101"), ("--rate", "99")):
            self.assertEqual(plan(*args).returncode, 2)

    def test_published_results_and_exports(self):
        tables, report = audit()
        self.assertEqual((report["trajectories"], report["successful_updates"]), (480, 24000))
        self.assertEqual((report["matched_contacts"], report["matched_retry_endpoints"]), (480, 120))
        self.assertEqual(len(tables["summary.csv"]), 96)
        self.assertEqual(len(tables["paired.csv"]), 504)
        self.assertTrue(all(r["mean_commits"] == 50 for r in tables["summary.csv"] if r["endpoint"] == "updates"))
        self.assertTrue(all(r["wins"]+r["ties"]+r["losses"] == 10 for r in tables["paired.csv"]))
        example, = [r for r in tables["paired.csv"] if r["metric"] == "accuracy_pct"
                    and r["contrast"] == "updates_minus_contacts" and r["dataset"] == "MNIST"
                    and r["method"] == "FedFE (Ours)" and r["drop_pct"] == 20]
        self.assertAlmostEqual(example["delta_pp"], 2.245)
        self.assertAlmostEqual(example["ci95_low_pp"], 1.926789)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            export(out, tables, report)
            draw(tables, out / "changes.svg")
            for name in (*tables, "audit.json", "tables.md", "changes.svg"):
                self.assertEqual((out / name).read_bytes(), (ARCHIVE / name).read_bytes())
            with self.assertRaises(FileExistsError):
                export(out, tables, report)
