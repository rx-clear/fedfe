"""PF-G1 policy controls, archived evidence and validation failures. No image downloads."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np

from experiments import pf_ablation as experiment
from fedfe.analysis import pf_ablation as audit
from fedfe.range_check import fixed31


class AblationTests(unittest.TestCase):
    def setUp(self):
        self.weights = np.arange(1, 6)
        self.delta = np.repeat(np.array([1.1, 3, 5, 7, 49])[:, None] / 512, 16, axis=1)
        self.delta.setflags(write=False)
        self.key = dict(model_hash='a' * 64, step=2, arm='review')

    def test_policy_comparison_uses_the_same_floats(self):
        for arm, scale, retries in [('fixed128', 128, 0), ('initial', 256, 0), ('review', 512, 1)]:
            opts = dict(mode='fixed', scale=128) if arm == 'fixed128' else {}
            batch = fixed31.encode_round(self.delta, **opts)
            z, actual, retry, costs = experiment.aggregate(dict(self.key, arm=arm), self.delta,
                                                          self.weights, batch, None)
            self.assertEqual((actual, retry, costs), (scale, retries, []))
            expected = sum(i * round(float(x) * scale) for i, x in enumerate(self.delta[:4, 0], 1))
            np.testing.assert_array_equal(z, np.full(16, expected))

    def test_fixed_infeasible_stays_visible(self):
        updates = self.delta.copy()
        updates[4, 0] = .3  # Fits at 64 only.
        sites, head, state = [None] * 5, np.zeros(16), [None] * 5
        with patch.object(experiment, 'init', return_value=(sites, head, state, self.weights)), \
             patch.object(experiment.model, 'local_updates', return_value=(updates, state)) as train, \
             patch.object(experiment.model, 'evaluate', return_value=dict(accuracy=.75, macro_f1=.5)):
            rows, scores, attempts = experiment.train(('Example', 101, 2, 'plain'))
        self.assertEqual(train.call_count, 4)  # One warm-up plus three policies. No retry training.
        self.assertEqual(len(rows), 2)
        self.assertFalse(attempts)
        fixed = next(r for r in scores if r['arm'] == 'fixed128')
        self.assertEqual((fixed['status'], fixed['completed'], fixed['accuracy_4_pct']),
                         ('infeasible', 0, ''))
        reviewed = next(r for r in rows if r['arm'] == 'review')
        self.assertEqual((reviewed['initial'], reviewed['final'], reviewed['retry']), (64, 512, 1))
        self.assertIsInstance(reviewed['fixed128_mae'], float)  # All four fit for the replay.

    def test_bad_scale_or_mass_rejected(self):
        row = audit.read(audit.ARCHIVE / 'long' / 'rounds.csv')[0]
        audit.check_round(row)
        for patch_values in (dict(mass='0'), dict(retry='1'), dict(final='42'),
                             dict(aggregate_mae='nan'), dict(numerator='10')):
            with self.assertRaises(ValueError):
                audit.check_round(dict(row, **patch_values))

    def test_retry_cannot_send_a_share_or_reuse_a_session(self):
        folder = audit.ARCHIVE / 'encrypted'
        first = next(r for r in audit.read(folder / 'attempts.csv') if r['outcome'] == 'retry')
        row = next(r for r in audit.read(folder / 'rounds.csv') if all(
            first[k] == r[k] for k in ('dataset', 'seed', 'arm', 'step')))
        seen = set()
        audit.check_attempt(row, first, 1, seen)
        with self.assertRaises(ValueError):
            audit.check_attempt(row, first, 1, seen)
        for change in (dict(sent='1'), dict(key_rows='2'), dict(proof_B='0'), dict(outcome='ok')):
            with self.assertRaises(ValueError):
                audit.check_attempt(row, dict(first, **change), 1, set())

    @unittest.skipUnless(find_spec('pyblst'), 'Install requirements-matched.txt for live PF-G1')
    def test_g1_release_after_retry(self):
        from research.pf_g1.serial import pf_g1
        batch = fixed31.encode_round(self.delta)
        z, scale, retry, costs = experiment.aggregate(self.key, self.delta, self.weights, batch,
                                                       pf_g1.identities())
        np.testing.assert_array_equal(z, np.full(16, 50))
        self.assertEqual((scale, retry), (512, 1))
        self.assertEqual([r['outcome'] for r in costs], ['retry', 'ok'])
        self.assertNotEqual(costs[0]['session'], costs[1]['session'])

    def test_offline_rebuild(self):
        with redirect_stdout(StringIO()):
            audit.audit_archive()
