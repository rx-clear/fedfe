"""Regression checks for the common encoder, receiver and experiment records."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from fedfe.core.model import initial, local_updates, make_data, quantize
from fedfe.core.output_data import new_folder
from fedfe.core.study import simulate_variant, summarize
from fedfe.crypto.benchmark import fixture
from fedfe.paths import ROOT
from fedfe.range_check.policy import apply_personal, encode_round


class QuantizationTests(unittest.TestCase):
    def test_wdbc_default_preserves_all_coordinates(self):
        data = make_data("WDBC", "iid", 11)
        delta, _ = local_updates(data, *initial(data, "WDBC", 11))
        old = encode_round(delta, mode="legacy")
        fixed = encode_round(delta, mode="fixed")
        dynamic = encode_round(delta)
        self.assertEqual((delta.size, old.raw_peak, old.clipped), (80, 62, 34))
        np.testing.assert_array_equal(old.values, np.clip(np.rint(512 * delta), -31, 31))
        np.testing.assert_array_equal(fixed.values, quantize(delta))
        self.assertFalse(fixed.accepted().any())
        self.assertEqual((dynamic.scale, dynamic.limit, dynamic.clipped), (256, 31, 0))
        self.assertTrue(dynamic.accepted().all())
        self.assertLessEqual(np.max(abs(dynamic.values / dynamic.scale - delta)), 0.5 / dynamic.scale)

    def test_receive_verifies_values_again_after_profile_selection(self):
        head = np.array([[1.0]])
        weights = np.arange(1, 6)
        private = [object() for _ in weights]
        candidates = [object() for _ in weights]
        batch = encode_round(weights[:, None] / 512)
        self.assertEqual(batch.limit, 8)
        batch.values[-1, 0] = -9
        new, states, valid = apply_personal(head, private, candidates, weights, batch)
        np.testing.assert_array_equal(valid, [True, True, True, True, False])
        self.assertAlmostEqual(new.item(), 1 + 30 / (10 * 512))
        self.assertEqual(states, candidates[:4] + private[4:])
        batch.values[-2, 0] = 9
        new, states, _ = apply_personal(head, private, candidates, weights, batch)
        self.assertIs(new, head)
        self.assertIs(states, private)

    def test_fixed_custom_bounds_and_proof_profiles(self):
        d = np.array([[-8], [8], [0], [1], [9]]) / 512
        fixed = encode_round(d, mode="fixed", limit=8)
        np.testing.assert_array_equal(fixed.accepted(), [True] * 4 + [False])
        self.assertEqual(fixed.values[-1, 0], 9)
        self.assertEqual(encode_round(d, target=4).limit, 8)
        self.assertEqual(encode_round(d).limit, 16)
        proof = encode_round(d, proof=True)
        self.assertEqual((proof.scale, proof.limit), (512, 31))
        with self.assertRaises(ValueError):
            encode_round(d, mode="fixed", limit=8, proof=True)

    def test_invalid_options_and_updates(self):
        for kwargs in (dict(mode="unknown"), dict(scale=512), dict(mode="legacy", limit=8),
                       dict(mode="fixed", limit=0), dict(mode="fixed", limit=32),
                       dict(mode="fixed", scale=13), dict(target=3)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                encode_round(np.zeros((5, 1)), **kwargs)
        for invalid in (np.nan, np.inf, 1e30):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                encode_round(np.full((5, 1), invalid), mode="fixed")
        with self.assertRaises(ValueError):
            encode_round(np.array([[0.0], [0.0], [0.0], [0.9], [0.9]]))

    def test_no_accuracy_or_weight_for_failed_first_round(self):
        data = make_data("WDBC", "iid", 11)
        meta = dict(dataset="WDBC", seed=11, scenario="clean", split="iid", alpha="")
        opts = SimpleNamespace(rounds=2, quantization="fixed", scale=512, limit=31)
        rows, record = simulate_variant(data, "personal_q", meta, opts, np.zeros(5, bool))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["committed_weight"], 0)
        self.assertEqual(rows[0]["clipped_coordinates"], 0)
        self.assertEqual(record["status"], "insufficient_contributors")
        self.assertEqual(record["completed_rounds"], 0)
        self.assertEqual(record["last_committed_accuracy"], "")
        summary = summarize([record])[0]
        self.assertEqual(summary["last_committed_accuracy_mean"], "")
        self.assertEqual(summary["accuracy_mean"], "")

    def test_proof_fixture_and_scale_switch(self):
        data = make_data("WDBC", "iid", 1)
        head, private = initial(data, "WDBC", 1)
        weights = np.array([len(site[1]) for site in data])
        for scale in (128, 256):
            delta, candidates = local_updates(data, head, private)
            batch = encode_round(delta, proof=True)
            self.assertEqual((batch.scale, batch.limit, batch.clipped), (scale, 31, 0))
            head, private, valid = apply_personal(head, private, candidates, weights, batch)
            self.assertTrue(valid.all())
        values, first, second = fixture("WDBC")
        self.assertEqual((len(values), first), (16, 256))
        self.assertLessEqual(max(map(abs, values)), 31)
        self.assertEqual(fixture("WDBC", quantization="legacy")[1:], (512, 512))
        with self.assertRaises(ValueError):
            fixture("WDBC", quantization="fixed", scale=512)

    def test_cli_records_effective_limits_and_rejects_conflicting_flags(self):
        with tempfile.TemporaryDirectory() as root:
            cmd = [sys.executable, "-m", "fedfe", "legacy", "compare", "--out", root,
                   "--dataset", "WDBC", "--seeds", "11", "--split", "iid",
                   "--rounds", "2", "--no-plot", "--scale", "256", "--limit", "24"]
            invalid = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("--quantization fixed", invalid.stderr)
            self.assertFalse(list(Path(root).iterdir()))
            subprocess.run(cmd + ["--quantization", "fixed"], cwd=ROOT,
                           capture_output=True, check=True, timeout=60)
            folder, = Path(root).iterdir()
            with (folder / "rounds.csv").open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            first = next(r for r in rows if r["method"] == "personal_q")
            self.assertEqual((first["quantization"], first["scale"], first["limit"]),
                             ("fixed", "256", "24"))
            self.assertEqual(first["clipped_coordinates"], "0")
            self.assertTrue(first["range_reject_ids"])
            self.assertEqual(next(r for r in rows if r["method"] == "fedavg")["scale"], "")

    def test_new_results_cannot_enter_the_archived_report(self):
        with tempfile.TemporaryDirectory() as root:
            for mode in ("legacy", "dynamic", "fixed"):
                args = SimpleNamespace(task="crypto", out=root, quantization=mode, scale=None)
                meta = json.loads((new_folder(args) / "config.json").read_text(encoding="utf8"))
                self.assertEqual(meta["client_clipping"], mode == "legacy")
                self.assertEqual(meta["profile"] == "range_only_v1", mode == "legacy")
                self.assertEqual(meta["limit"], 31)
                self.assertEqual(meta["scale"], None if mode == "dynamic" else 512)
