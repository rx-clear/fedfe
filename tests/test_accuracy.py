"""Public fixtures and synthetic small shapes, never used as reported scores."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock, skipUnless

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from fedfe.accuracy import runner
    from fedfe.accuracy.components import COMPONENTS
    from fedfe.accuracy.data import ALL, MED, Data, partition
    from fedfe.accuracy.learner import METHODS, Engine, Model, robust
    from fedfe.accuracy.protocol import aggregate
    from fedfe.accuracy.report import scores


@skipUnless(HAS_TORCH, "Optional torch training")
class AccuracyTest(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.args = SimpleNamespace(
            device="cpu",
            steps=4,
            batch=8,
            model="light",
            target=5,
            lr=0.04,
            rounds=3,
            split="val",
            eval_every=1,
            checkpoint=1,
        )
        rng = np.random.default_rng(11)
        pool = [
            (rng.integers(256, size=(n, 1, 8, 8), dtype=np.uint8), np.arange(n) % 3)
            for n in (200, 60, 60)
        ]
        self.d = Data("synthetic", pool, 101, 0.5, "val")

    def test_partition(self):
        self.assertEqual((len(ALL), len(MED)), (29, 18))
        y = np.arange(1200) % 10
        for alpha in [0, 0.1, 0.5, 1]:
            a, b = partition(y, y[:101], 101, alpha)
            self.assertEqual(sorted(np.concatenate(a)), list(range(len(y))))
            self.assertEqual(sorted(np.concatenate(b)), list(range(101)))
            for x, y0 in zip(a, partition(y, y[:101], 101, alpha)[0]):
                np.testing.assert_array_equal(x, y0)

    def test_selection_retry_and_abort(self):
        d = np.array([[0.01, 0.006]] * 4 + [[0.1, 0.006]])
        w = np.array([90, 204, 132, 83, 37])

        def run(mode, case):
            return aggregate(d, w, mode, case, 5, 2, np.zeros(2))

        x, r = run("review", "overflow_1")
        np.testing.assert_array_equal(x, np.rint(d[0] * 512) / 512)
        self.assertEqual(
            (r["attempts"], r["scale"], r["weight"], r["admitted"]), (2, 512, 509, "1 2 3 4")
        )
        self.assertEqual(run("initial", "overflow_1")[1]["scale"], 256)
        self.assertEqual(run("unchecked", "overflow_1")[1]["wrong_accept"], 1)
        self.assertIsNone(run("review", "overflow_2")[0])
        self.assertEqual(run("review", "overflow_2")[1]["committed"], 0)
        d[0] = 5
        self.assertEqual(run("review", "clean")[1]["status"], "preflight_no_fit")

    @skipUnless(
        importlib.util.find_spec("pyblst") and importlib.util.find_spec("py_ecc"), "optional protocol"
    )
    def test_real_component(self):
        from research.pf_g1.serial.pf_g1 import identities

        z = np.array([[0.01]] * 4 + [[0.1]])
        ids = identities()
        for case in (
            "clean",
            "invalid_proof",
            "bad_share",
            "bad_reply",
            "dropout",
            "bad_key",
            "overflow_2",
        ):
            result, r = aggregate(z, [1, 2, 3, 4, 5], "pf-g1", case, 5, 2, np.zeros(1), ids)
            if case in ("bad_key", "overflow_2"):
                self.assertIsNone(result)
                continue
            self.assertEqual(r["weight"], 10 if case in ("invalid_proof", "bad_share") else 15)
            self.assertEqual(r["key_rows"], 2)
            self.assertEqual(r["valid_replies"], 5 if case == "clean" else 4)

    def test_all_training_methods(self):
        for method in METHODS:
            if method in (*COMPONENTS, "pf-g1", "FedBN"):
                continue
            with self.subTest(method=method):
                e = Engine(self.d, self.args, method, 101)
                for n in range(1, 4):
                    self.assertEqual(e.advance(n, "clean")["committed"], 1)
                pred = runner.predict(e)
                self.assertTrue(np.isfinite(pred["p"]).all())
        a = torch.tensor([[1.0], [1.0], [1.0], [1.0], [100.0]])
        for m in ("Median", "TrimmedMean", "Krum", "Multi-Krum", "RFA", "ARC-Trim"):
            self.assertAlmostEqual(float(robust(a, m)), 1, places=4)

    def test_models_metrics(self):
        for name, dims in [("cnn", (3, 32, 32)), ("cnn3d", (1, 12, 12, 12)), ("resnet18", (3, 32, 32))]:
            if name == "resnet18" and not importlib.util.find_spec("torchvision"):
                continue
            self.assertEqual(Model(dims, 10, name)(torch.zeros(2, *dims)).shape, (2, 10))
        self.args.model = "cnn"
        e = Engine(self.d, self.args, "FedBN", 101)
        e.advance(1, "clean")
        self.assertTrue(e.bn)
        self.assertFalse(
            torch.equal(e.clients[0].base[1].running_mean, e.clients[1].base[1].running_mean)
        )
        a = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0]])
        result = scores(a, a * 0.9 + 0.05, "multi")
        self.assertEqual((result["auc_labels"], result["accuracy"], result["auroc"]), (2, 100, 1))
        self.assertEqual(scores(np.arange(3), np.eye(3), "ordinal")["kappa"], 1)
        self.assertIsNone(scores(np.array([0]), np.array([[0.8, 0.2]]), "single")["recall"])

    def test_resume(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            conf = {"method": "review", "case": "within_flip", "seed": 101}
            runner.run_one(self.d, self.args, conf, p / "normal")
            old = Engine.advance

            def pause(e, step, case):
                if step == 2:
                    raise InterruptedError
                return old(e, step, case)

            with mock.patch.object(Engine, "advance", pause), self.assertRaises(InterruptedError):
                runner.run_one(self.d, self.args, conf, p / "resume")
            runner.run_one(self.d, self.args, conf, p / "resume")
            first, second = [
                json.loads((p / d / "record.json").read_text()) for d in ("normal", "resume")
            ]
            self.assertEqual(first["model_digest"], second["model_digest"])
            self.assertEqual(runner.run_one(self.d, self.args, conf, p / "resume"), "cached")
            with self.assertRaises(ValueError):
                runner.run_one(self.d, self.args, dict(conf, seed=102), p / "resume")

    def test_paired_effect_and_report_integrity(self):
        import pandas as pd

        from fedfe.accuracy.report import check_rows, pairs

        rows = []
        for m, c, accs in [
            ("review", "clean", [80.0, 81.0, 79.0]),
            ("review", "overflow_1", [70.0, 70.0, None]),
            ("unchecked", "overflow_1", [66.0, 68.0, 70.0]),
        ]:
            for j, a in enumerate(accs):
                rows.append(
                    {
                        "dataset": "public",
                        "seed": j,
                        "alpha": 0.5,
                        "signature": str(j),
                        "method": m,
                        "case": c,
                        "accuracy": a,
                    }
                )
        contrasts = pairs(pd.DataFrame(rows))
        matched = contrasts[(contrasts.reference == "unchecked") & (contrasts.method == "review")].iloc[
            0
        ]
        self.assertEqual((matched.n, matched.delta_pp), (2, 3))
        self.assertTrue(matched.lo95_pp < 3 < matched.hi95_pp)
        before = contrasts[contrasts.reference == "review"].iloc[0]
        self.assertEqual(before.drop_pp, 10.5)
        conf = {"case": "overflow_2", "rounds": 10, "method": "review", "target": 5, "weights": [1] * 5}
        r = {"status": "insufficient_contributors", "rows": []}
        for step in (1, 2):
            _, row = aggregate(
                np.full((5, 2), 0.01), conf["weights"], "review", "overflow_2", 5, step, np.zeros(2)
            )
            r["rows"].append(dict(step=step, **row))
        check_rows(conf, r, set())
        row = r["rows"][-1]
        row["invalid"] = "1 2"
        with self.assertRaises(ValueError):
            check_rows(conf, r, set())

    @skipUnless(importlib.util.find_spec("Crypto"), "optional SecAgg")
    def test_secagg_double_mask(self):
        from fedfe.accuracy.secagg import sum_honest

        rows = [[i, -i * 3, 0] for i in range(5)]
        z, size = sum_honest(rows)
        np.testing.assert_array_equal(z, np.array([10, -30, 0]))
        self.assertGreater(size, 60)
        with self.assertRaises(ValueError):
            sum_honest(rows[:-1])

    def test_coarse_retry(self):
        d = np.full((5, 16), 0.0031)
        for name, attempts in [("initial", 1), ("review", 2)]:
            _z, r = aggregate(d, [5, 10, 20, 7, 2], name, "overflow_coarse", 5, 2, d[0])
            self.assertEqual(r["attempts"], attempts)
            self.assertEqual(r["first_scale"], 128)
            self.assertEqual(r["scale"], 512 if attempts == 2 else 128)
            self.assertEqual(r["weight"], 42)
        self.assertTrue((d == 0.0031).all())


class ViewerTests(TestCase):
    def test_offline_summary(self):
        from fedfe.accuracy.dashboard import write

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "results.html"
            with self.assertRaises(ValueError):
                write(root, target)
            report = root / "ac_main" / "report"
            report.mkdir(parents=True)
            for name in ("summary", "per_seed", "paired", "agreement"):
                (report / (name + ".csv")).write_text(
                    "dataset,accuracy,model_digest\n</script>,0,private\n", encoding="utf-8"
                )
            write(root, target)
            text = target.read_text(encoding="utf-8")
            self.assertNotIn("/*DATA*/", text)
            self.assertEqual(text.count("</script>"), 1)
            self.assertNotIn("private", text)
            self.assertIn('"accuracy":"0"', text)
