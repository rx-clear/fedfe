"""运行 python -m unittest -v tests.test_training。测试只依赖训练部分。"""

import unittest
from types import SimpleNamespace
import numpy as np
from fedfe.core.model import make_data, initial, prob
from fedfe.baselines.fedavg import average_models, gradients, client_update
from fedfe.core.study import simulate_variant, paired_rows, summarize, distribute_labels


class TrainingChecks(unittest.TestCase):
    def setUp(self):
        self.options = SimpleNamespace(epochs=3, batch_size=0, lr=0.1, mu=0.0, rounds=5)
        self.data = make_data("WDBC", "non_iid", 11)
        self.meta = dict(dataset="WDBC", split="non_iid", seed=11, alpha=0.5, scenario="clean")

    def test_sample_weights(self):
        values = [(np.array([1.0, 5.0]), np.array([-1.0])), (np.array([9.0, 1.0]), np.array([3.0]))]
        answer = average_models(values, [1, 3])
        np.testing.assert_allclose(answer[0], [7.0, 2.0])
        np.testing.assert_allclose(answer[1], [2.0])

    def test_one_full_batch_epoch_equals_pooled_step(self):
        start, pr = initial(self.data, "WDBC", 11)
        weights = np.array([len(v[1]) for v in self.data])
        params = (start, *pr[0])
        local = [client_update(params, site, 1, 0, 0.1, 0.0, 1) for site in self.data]
        pooled = (
            np.concatenate([s[0] for s in self.data]),
            np.concatenate([s[1] for s in self.data]),
            None,
            None,
        )
        target = client_update(params, pooled, 1, 0, 0.1, 0.0, 1)
        for x, y in zip(average_models(local, weights), target, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-13)

    def test_joint_gradient(self):
        for ds in ("WDBC", "Digits"):
            local = make_data(ds, "iid", 11)
            head, pr = initial(local, ds, 11)
            params = (head, *pr[0])
            x, y = local[0][0][:8], local[0][1][:8]

            def loss():
                H, A, a, b = params
                p = prob(np.tanh(x @ A + a) @ H + b)
                true_p = (
                    np.where(y, p[:, 0], 1 - p[:, 0]) if H.shape[1] == 1 else p[np.arange(len(y)), y]
                )
                return -np.log(true_p).mean()

            for parameter, grad in zip(params, gradients(params, x, y), strict=True):
                old = parameter.flat[0]
                h = 1e-6
                parameter.flat[0] = old + h
                upper = loss()
                parameter.flat[0] = old - h
                lower = loss()
                parameter.flat[0] = old
                self.assertAlmostEqual(grad.flat[0], (upper - lower) / (2 * h), places=6)

    def run_variant(self, name, scenario="clean", bad=()):
        mask = np.zeros(5, dtype=bool)
        for idx in bad:
            mask[idx - 1] = True
        return simulate_variant(self.data, name, dict(self.meta, scenario=scenario), self.options, mask)

    def test_zero_prox_fedavg_parity(self):
        self.options.batch_size = 13
        avg, _ = self.run_variant("fedavg")
        prox, _ = self.run_variant("fedprox")
        self.assertEqual([r["accuracy"] for r in avg], [r["accuracy"] for r in prox])
        self.assertEqual([r["macro_f1"] for r in avg], [r["macro_f1"] for r in prox])

    def test_valid_submissions_are_unchanged(self):
        for scenario in ("clean", "flip", "label"):
            normal, _ = self.run_variant("personal_unchecked", scenario, (5,))
            checked, record = self.run_variant("personal_q", scenario, (5,))
            self.assertEqual(checked[0]["included_ids"], "1 2 3 4 5")
            self.assertEqual(record["normal_rejected"], 0)
            for a, b in zip(normal, checked, strict=True):
                for key in ("accuracy", "macro_f1", "included_ids", "committed_weight"):
                    self.assertEqual(a[key], b[key])
            if scenario != "clean":
                self.assertEqual(record["abnormal_committed"], self.options.rounds - 1)

    def test_unchecked_control_accepts_modified_coordinate(self):
        _, rec = self.run_variant("personal_unchecked", "overflow", (5,))
        self.assertEqual(rec["abnormal_committed"], self.options.rounds - 1)
        self.assertEqual(rec["abnormal_rejected"], 0)

    def test_range_and_threshold(self):
        rows, report = self.run_variant("personal_q", "overflow", (4, 5))
        self.assertEqual(report["status"], "insufficient_contributors")
        self.assertEqual(report["completed_rounds"], 1)
        self.assertEqual(rows[-1]["range_reject_ids"], "4 5")
        self.assertEqual(rows[-1]["included_ids"], "")
        self.assertEqual(report["abnormal_committed"], 0)
        self.assertEqual(report["final_accuracy"], "")

    def test_exclusion_and_honest_denominator(self):
        rows, report = self.run_variant("personal_q", "overflow", (5,))
        self.assertEqual(report["completed_rounds"], self.options.rounds)
        self.assertEqual(report["normal_total"], 4 * (self.options.rounds - 1))
        self.assertEqual(report["abnormal_rejected"], self.options.rounds - 1)
        self.assertEqual(report["abnormal_committed"], 0)
        self.assertEqual(rows[0]["abnormal_ids"], "")
        for row in rows[1:]:
            self.assertEqual(row["included_ids"], "1 2 3 4")
            self.assertEqual(row["committed_weight"], sum(len(site[1]) for site in self.data[:4]))

    def test_failed_runs_not_used_in_final_contrast(self):
        _, stopped = self.run_variant("personal_q", "overflow", (4, 5))
        _, baseline = self.run_variant("fedavg", "overflow", (4, 5))
        rows = [
            stopped,
            baseline,
            dict(
                stopped,
                seed=22,
                status="completed",
                final_accuracy=0.65,
                final_macro_f1=0.42,
                final_control_sites_accuracy=0.59,
                final_worst_site_accuracy=0.5,
            ),
            dict(baseline, seed=22, final_accuracy=0.75),
        ]
        summary = summarize(rows)[0]
        self.assertEqual(summary["completion_pct"], 50)
        self.assertEqual(summary["accuracy_mean"], 0.65)
        contrast = paired_rows(rows)[0]
        self.assertEqual(contrast["paired_n"], 1)
        self.assertEqual(contrast["paired_seeds"], "22")
        self.assertAlmostEqual(contrast["accuracy_delta_pp"], -10)
        self.assertEqual(contrast["accuracy_delta_sd_pp"], "")

    def test_label_perturbation_keeps_test_and_first_round(self):
        changed = distribute_labels(self.data, np.array([0, 0, 0, 0, 1], bool), 2)
        for i, (original, noisy) in enumerate(zip(self.data, changed, strict=True)):
            np.testing.assert_array_equal(original[3], noisy[3])
            np.testing.assert_array_equal(original[1] if i < 4 else 1 - original[1], noisy[1])
        clean, _ = self.run_variant("fedavg", "clean", (5,))
        noisy, _ = self.run_variant("fedavg", "label", (5,))
        self.assertEqual(clean[0]["accuracy"], noisy[0]["accuracy"])


if __name__ == "__main__":
    unittest.main()
