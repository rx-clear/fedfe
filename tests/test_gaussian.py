"""Offline protocol checks on synthetic vectors. No scores from these fixtures enter reports."""

import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np

from fedfe.accuracy.gaussian import COMBINED, GAUSSIAN, attackers, disturb, draw
from fedfe.accuracy.protocol import aggregate


class GaussianTests(unittest.TestCase):
    def test_tape(self):
        a = draw("gauss", 102, 3, 5, 512)
        np.testing.assert_array_equal(a, draw("gauss_fit", 102, 3, 5, 512))
        np.testing.assert_array_equal(a, 4 * draw("gauss_low", 102, 3, 5, 512))
        np.testing.assert_array_equal(a, draw("gauss_high", 102, 3, 5, 512) / 4)
        for args in [(102, 3, 4), (102, 4, 5), (103, 3, 5)]:
            self.assertFalse(np.array_equal(a, draw("gauss", *args, 512)))
        base = np.full((5, 512), 0.01)
        for case in GAUSSIAN:
            self.assertEqual(disturb(base, case, 102, 1, 5)[1], {})
            two, meta = disturb(base, case, 102, 3, 5)
            self.assertEqual(meta["attack_dim"], 512)
            self.assertEqual(len(meta["noise_sha256"]), 64)
            np.testing.assert_array_equal(base[:3], two[:3])
            if case == "gauss_add":
                np.testing.assert_array_equal(two[-1], a + 0.01)
            if case == "gauss_two":
                self.assertEqual(attackers(case, 4), (4, 5))
                self.assertTrue((two[3] != two[4]).any())
            if case in (*COMBINED, "gauss_bound"):
                self.assertLessEqual(abs(two[-1]).max(), 31 / 512)
        np.testing.assert_array_equal(base, 0.01)

    @staticmethod
    def trial(method="review", case="gauss", step=2):
        return aggregate(
            np.full((5, 160), 0.01), [1] * 5, method, case, 5, step, np.zeros(160), seed=101
        )

    def test_admission_and_stop(self):
        checked, yes = self.trial()
        raw, no = self.trial("unchecked")
        self.assertEqual(yes["noise_sha256"], no["noise_sha256"])
        self.assertGreater(yes["out_coordinates"], 0)
        self.assertEqual(yes["admitted"], "1 2 3 4")
        self.assertEqual(no["wrong_accept"], 1)
        self.assertFalse(np.array_equal(checked, raw))
        np.testing.assert_array_equal(checked, 5 / 512)
        fitted = self.trial(case="gauss_fit")[1]
        self.assertEqual(fitted["noise_sha256"], yes["noise_sha256"])
        self.assertEqual(fitted["outside"], "")
        self.assertLess(fitted["first_scale"], 512)
        self.assertEqual(self.trial(case="gauss_bound")[1]["weight"], 5)
        self.assertEqual(self.trial(case="gauss_two")[1]["status"], "insufficient_contributors")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "training extras")
    def test_replay_and_evidence(self):
        from fedfe.accuracy.report import check_rows

        for case in set(GAUSSIAN) - set(COMBINED):
            rows = [dict(step=k, **self.trial(case=case, step=k)[1]) for k in (1, 2)]
            record = {
                "rows": rows,
                "status": "completed" if rows[-1]["committed"] else rows[-1]["status"],
            }
            conf = {
                "case": case,
                "seed": 101,
                "target": 5,
                "method": "review",
                "rounds": 2,
                "weights": [1] * 5,
            }
            check_rows(conf, record, set())
            for k, v in [("noise_sha256", "corrupt"), ("attack_max_q", -1), ("proxy_submissions", 8)]:
                with mock.patch.dict(rows[-1], {k: v}), self.assertRaises(ValueError):
                    check_rows(conf, record, set())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "training extras")
    def test_resume(self):
        import torch

        from fedfe.accuracy.data import Data
        from fedfe.accuracy.learner import Engine
        from fedfe.accuracy.runner import run_one

        torch.set_num_threads(1)
        opt = SimpleNamespace(
            device="cpu",
            steps=4,
            batch=8,
            model="light",
            target=5,
            lr=0.04,
            rounds=4,
            split="val",
            eval_every=1,
            checkpoint=1,
        )
        rng = np.random.default_rng(9)
        d = Data(
            "fixture",
            [
                (rng.integers(256, size=(n, 1, 8, 8), dtype=np.uint8), np.arange(n) % 3)
                for n in (200, 60, 60)
            ],
            101,
            0.5,
            "val",
        )
        cfg = {"seed": 101, "method": "review", "case": "gauss_add"}
        old = Engine.advance

        def interrupt(engine, step, case):
            if step == 3:
                raise InterruptedError()
            return old(engine, step, case)

        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            run_one(d, opt, cfg, a)
            with mock.patch.object(Engine, "advance", interrupt), self.assertRaises(InterruptedError):
                run_one(d, opt, cfg, b)
            run_one(d, opt, cfg, b)
            r, s = [json.loads((p / "record.json").read_bytes()) for p in (a, b)]
            self.assertEqual(r["model_digest"], s["model_digest"])
            self.assertEqual(*[[x.get("noise_sha256") for x in y["rows"]] for y in (r, s)])

    @unittest.skipUnless(
        importlib.util.find_spec("pyblst") and importlib.util.find_spec("py_ecc"), "protocol backend"
    )
    def test_encrypted(self):
        from research.pf_g1.serial.pf_g1 import identities

        signer = identities()
        for case in ("gauss_high", "gauss_bound", *COMBINED):
            out, row = aggregate(
                np.full((5, 16), 0.01), [1] * 5, "pf-g1", case, 5, 2, np.zeros(16), signer, seed=101
            )
            if case == "gauss_key":
                self.assertIsNone(out)
                self.assertEqual(row["status"], "key_rejected")
                continue
            self.assertEqual(row["key_rows"], 2)
            self.assertEqual(row["proxy_submissions"], int(case == "gauss_high"))
            if case in ("gauss_dropout", "gauss_reply"):
                self.assertEqual((row["weight"], row["valid_replies"]), (5, 4))
            ref = (
                "overflow_1"
                if case in ("gauss_share", "gauss_proof")
                else ("gauss_bound" if case in COMBINED else case)
            )
            expected, _ = aggregate(
                np.full((5, 16), 0.01), [1] * 5, "review", ref, 5, 2, np.zeros(16), seed=101
            )
            np.testing.assert_array_equal(out, expected)
