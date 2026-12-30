"""Synthetic training checks. No downloads needed."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments import client_trials as study


def demo_sites(classes):
    rng = np.random.default_rng(4)
    sites = []
    for j in range(5):
        n = 50 + 10*j
        sites.append((rng.random((n, 6)), np.arange(n) % classes,
                      rng.random((20, 6)), np.arange(20) % classes))
    head, state = study.model.initial(sites, 'WDBC' if classes == 2 else 'MNIST', 101)
    return sites, head, state, np.array([len(y) for _, y, _, _ in sites])


class ClientTrialTests(TestCase):
    def test_only_selected_training_labels_change(self):
        for classes in (2, 10):
            sites, *_ = demo_sites(classes)
            before = sites[4][1].copy()
            result = study.change_labels(sites, 5, classes)
            self.assertTrue(all(result[k] is sites[k] for k in range(4)))
            for k in (0, 2, 3):
                self.assertIs(result[4][k], sites[4][k])
            np.testing.assert_array_equal(result[4][1], (before+1) % classes)
            np.testing.assert_array_equal(sites[4][1], before)

    def test_non_default_client_and_paired_metrics(self):
        with patch.object(study, 'init', return_value=demo_sites(2)):
            rows, logs, sites, proof = study.simulate(('BreastMNIST', 111, 4, 2, False))
        self.assertFalse(proof)
        self.assertEqual(len(sites), 5)
        self.assertEqual({r['eval_ids'] for r in rows}, {'1 3 4 5'})
        self.assertEqual({r['eval_n'] for r in rows}, {80})
        first = {r['case']: r for r in logs if r['step'] == 2}
        self.assertEqual(first['overflow_1']['rejected_ids'], '2')
        self.assertEqual(first['overflow_1']['mass'], 290)
        self.assertEqual(first['unchecked_1']['mass'], 350)
        self.assertEqual(first['overflow_2']['rejected_ids'], '2 5')
        self.assertEqual(first['overflow_2']['included_ids'], '')
        for case in ('clean', 'within_flip', 'label_shift'):
            self.assertEqual(first[case]['accepted_ids'], '1 2 3 4 5')
        table = {r['case']: r for r in study.summarize(rows)}
        self.assertEqual(table['clean']['accuracy_vs_clean_pp'], 0)
        self.assertEqual(table['overflow_1']['rejected_submissions'], 3)
        self.assertEqual(table['overflow_2']['completed'], 0)
        self.assertEqual(table['overflow_2']['accuracy_pct'], '')
        self.assertEqual(table['overflow_2']['paired_n'], 0)

    def test_ten_class_paths_and_no_fit(self):
        for ds in ('MNIST', 'CIFAR-10'):
            with patch.object(study.vision, 'init_vision', return_value=demo_sites(10)):
                rows, logs, _, _ = study.simulate((ds, 101, 3, 5, False))
            self.assertEqual({r['eval_split'] for r in rows}, {'test'})
            self.assertEqual(sum(r['status']=='completed' for r in rows), 5)
            self.assertEqual(len(logs), 11)
        sites, head, state, w = demo_sites(2)
        def huge_delta(sites, h, states):
            return np.ones((5, h.size)), states
        with patch.object(study, 'init', return_value=(sites, head, state, w)), \
                patch.object(study.model, 'local_updates',
                             side_effect=[(np.zeros((5, 16)), state)] +
                             [huge_delta(sites, head, state) for _ in study.CASES]):
            rows, logs, _, _ = study.simulate(('BreastMNIST', 101, 3, 5, False))
        self.assertEqual(len(logs), 0)
        self.assertEqual({r['status'] for r in rows}, {'preflight_no_fit'})
        self.assertTrue(all(r['macro_f1_pct'] == '' for r in rows))

    def test_medical_archive_and_earlier_controls(self):
        from fedfe.analysis.client_trials import audit, verify_medical_references, ARCHIVE
        folder = ARCHIVE / 'medical30'
        rows = audit(folder)
        self.assertEqual(len(rows), 18)
        for row in rows:
            if row['case'] == 'overflow_2':
                self.assertEqual(row['stopped'], 30)
            else:
                self.assertEqual(row['completed'], 30)
        verify_medical_references(folder)

    def test_pf_log_rejects_early_output(self):
        from fedfe.analysis.client_trials import verify_attempts
        step = dict(dataset='MNIST', seed='101', client='5', accepted_ids='1 2 3',
                    committed='0', retry='0', overflow_ids='4 5', scale_before='256')
        r = dict(seed='101', client='5', step='2', scale='256', members='1 2 3 4 5',
                 admitted='1 2 3', outcome='abort', sent='0', key_rows='0',
                 matched_coordinates='0', invalid_proof_ids='4 5', session='a'*64)
        key = ('MNIST', 'overflow_2', '1')
        verify_attempts({key:r}, 'overflow_2', step, 160, set())
        for field in ('matched_coordinates', 'sent', 'key_rows'):
            with self.assertRaises(ValueError):
                verify_attempts({key:dict(r, **{field:'1'})}, 'overflow_2', step, 160, set())

    def test_five_task_archive(self):
        from fedfe.analysis.client_trials import audit, ARCHIVE
        rows = audit(ARCHIVE/'pilot')
        self.assertEqual(len(rows), 30)
        self.assertEqual(sum(r['completed'] for r in rows), 75)
        self.assertEqual(sum(r['rejected_submissions'] for r in rows if r['case']=='overflow_1'), 735)
