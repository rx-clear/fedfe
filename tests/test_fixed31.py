"""The dynamic policy must give the same integers to both experimental paths."""
import unittest

import numpy as np

from fedfe.analysis import audit_base as audit
from fedfe.range_check.fixed31 import (
    NO_FIT, POLICY_ID, PROFILES, encode_round, first_fit, select,
)


class FixedRangeTests(unittest.TestCase):
    def test_scales_and_round_to_even(self):
        self.assertEqual(PROFILES, ((512, 31), (256, 31), (128, 31), (64, 31)))
        for j, (scale, _) in enumerate(PROFILES, 1):
            for sign in (-1, 1):
                tie = sign * 31.5 / scale
                self.assertEqual(first_fit([np.nextafter(tie, 0)]), j)
                self.assertEqual(first_fit([tie]), j + 1)
            delta = np.tile([-31, -17, -16, -9, -8, 0, 8, 9, 16, 17, 31], (5, 1)) / scale
            for target in (4, 5):
                for proof in (False, True):
                    b = encode_round(delta, target=target, proof=proof)
                    self.assertEqual((b.profile, b.scale, b.limit, b.clipped), (j, scale, 31, 0))
                    np.testing.assert_array_equal(b.values, delta * scale)
                    self.assertTrue(b.accepted().all())

    def test_target_changes_scale_and_acceptance(self):
        delta = np.array([1, 2, 3, 4, 32])[:, None] / 512
        for target, scale, last, count in [(4, 512, 32, 4), (5, 256, 16, 5)]:
            plain = encode_round(delta, target=target)
            protected = encode_round(delta, target=target, proof=True)
            for b in (plain, protected):
                self.assertEqual(b.reports, (1, 1, 1, 1, 2))
                self.assertEqual((b.scale, b.limit, b.clipped), (scale, 31, 0))
                self.assertEqual(b.values[-1, 0], last)
                self.assertEqual(b.accepted().sum(), count)
            np.testing.assert_array_equal(plain.values, protected.values)
            np.testing.assert_array_equal(plain.accepted(), protected.accepted())

    def test_no_fit_is_not_a_fifth_profile(self):
        self.assertEqual(NO_FIT, 5)
        self.assertEqual(select([1, 1, 2, 3, NO_FIT], target=5), 3)
        self.assertIsNone(select([1, 2, 3, NO_FIT, NO_FIT]))
        self.assertIsNone(select([1, 2, 3, True, 0]))
        for proof in (False, True):
            with self.assertRaises(ValueError):
                encode_round(np.array([0, 0, 0, .5, -.5])[:, None], proof=proof)

    def test_archive_and_live_tables_cannot_be_swapped(self):
        new = dict(range_policy=POLICY_ID, profiles_scale_limit=list(map(list, PROFILES)))
        old = dict(profiles_scale_limit=list(map(list, audit.ARCHIVED_PROFILES)))
        self.assertEqual(audit.test_policy(audit.profiles_for_config(new)), 6250)
        self.assertEqual(audit.test_policy(audit.profiles_for_config(old)), 33614)
        for bad in ({}, dict(old, range_policy=POLICY_ID), dict(new, range_policy="unknown"),
                    dict(profiles_scale_limit=new["profiles_scale_limit"])):
            with self.assertRaises(ValueError):
                audit.profiles_for_config(bad)

    def test_real_proof_boundary(self):
        from fedfe.crypto import block_proof as bp
        public, secret = bp.new_example(3, 2)
        ct, proof = bp.prove(public, secret, [-31, 0, 31])
        self.assertTrue(bp.verify(public, ct, proof))
        for endpoint in (-32, 32):
            with self.assertRaises(ValueError):
                bp.prove(public, secret, [0, endpoint, 0])


if __name__ == "__main__":
    unittest.main()
