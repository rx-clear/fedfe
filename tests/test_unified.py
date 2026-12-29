"""Boundaries between the baseline and the paper, exercised in the same process."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments.blocksys.audit import audit, compare_replay
from fedfe.cli import COMMANDS
from fedfe.range_check import fixed31, policy
from fedfe.range_check.review import ScaleReview


class IntegrationTests(TestCase):
    def test_experiment_entry_points_stay_independent(self):
        self.assertEqual(COMMANDS["retry"][0], "experiments.drop_retry")
        self.assertEqual(COMMANDS["review"][0], "experiments.review")
        self.assertEqual(COMMANDS["multiclient"][0], "experiments.multiclient")
        self.assertEqual(COMMANDS["delivery"][0], "experiments.delivery")

    def test_no_global_policy_switch(self):
        data = np.array([[1], [2], [3], [4], [12]]) / 512
        baseline = policy.encode_round(data, target=4)
        paper = fixed31.encode_round(data, target=4)
        self.assertEqual((baseline.limit, paper.limit), (8, 31))
        self.assertEqual((baseline.accepted().sum(), paper.accepted().sum()), (4, 5))
        self.assertEqual(policy.encode_round(data, target=4).reports, baseline.reports)
        self.assertEqual(policy.select([1] * 20, 20), 1)
        self.assertEqual((policy.NO_FIT, fixed31.NO_FIT), (7, 5))

    def test_replay_rejects_changed_number_or_missing_row(self):
        with TemporaryDirectory() as tmp:
            x, y = Path(tmp)/"a.csv", Path(tmp)/"b.csv"
            header = "step,aggregate_mae_64\n"
            x.write_text(header+"2,0.1\n")
            for change in ["", "3,0.1\n", "2,0.2\n", "2,\n"]:
                y.write_text(header+change)
                with self.assertRaises(ValueError):
                    compare_replay(x,y)

    def test_cannot_overwrite_an_existing_export(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                audit(export=Path(tmp))

    def test_review_can_exclude_the_first_registered_client(self):
        # The public bases must be derived from a member in the active roster.
        from fedfe.crypto import protocol as p, block_proof as bp
        from fedfe.crypto.verification import verification_pool
        review = ScaleReview((fixed31.NO_FIT, 1, 1, 1, 1))
        self.assertEqual(review.members, (2, 3, 4, 5))
        with patch.object(p, "DIM", 1), patch.object(p, "W", {i:i for i in p.U}), \
             patch.object(p, "BASE", None, create=True), patch.object(p, "J", None, create=True), \
             verification_pool(bp) as verifier, redirect_stdout(StringIO()):
            system, gt = p.setup_system()
            reg = p.register_clients(system)
            stores = {i: p.LocalSlots(i) for i in review.members}
            for store in stores.values():
                store.fill(reg[2])
            trace = {}
            output, accepted, _ = p.secure_round(
                np.zeros(1), {i:[1] for i in review.members}, reg, gt, stores, None, 1, False,
                scale=review.scale, previous_scale=None, verifier=verifier,
                scale_review=review, test_trace=trace)
            self.assertEqual(accepted, (2, 3, 4, 5))
            self.assertNotIn(1, trace["responses"])
            self.assertEqual(output[0].tolist(), [14])
            self.assertEqual(output[3]["key_rows_verified"], 2)
