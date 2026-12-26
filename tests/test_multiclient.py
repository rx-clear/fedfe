"""Training and offline checks without downloads or long-running crypto sessions."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import numpy as np

from fedfe.analysis.multiclient import audit, read_csv
from fedfe.analysis.multiclient_plot import draw
from fedfe.datasets import meddata
from fedfe.paths import RESULTS, ROOT
from fedfe.range_check.policy import encode_round
from fedfe.recovery import session
from fedfe.recovery.training import LocalTrainer, TrainingRound, head_hash, pack, reference_trace


def synthetic(n):
    pools = [(np.arange(size)[:, None], np.arange(size) % 2) for size in (546, 78)]
    with patch.object(meddata, "arrays", return_value=pools):
        return meddata.make_data("BreastMNIST", "iid", 101, clients=n)


class MultiClientTests(unittest.TestCase):
    def test_partition_covers_both_pools_once(self):
        for n in (5, 10, 20):
            sites = synthetic(n)
            self.assertEqual(len(sites), n)
            self.assertTrue(all(len(y) >= 25 and len(v) for _, y, _, v in sites))
            for column, size in ((0, 546), (2, 78)):
                ids = np.concatenate([site[column] for site in sites]).ravel()
                np.testing.assert_array_equal(np.sort(ids), np.arange(size))
        with self.assertRaises(ValueError):
            synthetic(11)

    def test_scale_covers_last_client_without_clipping(self):
        for n in (10, 20):
            delta = np.zeros((n, 16))
            delta[-1, 2] = 0.1
            batch = encode_round(delta, target=n, proof=True)
            self.assertEqual((batch.scale, batch.raw_peak, batch.clipped), (256, 26, 0))
            self.assertTrue(batch.accepted().all())

    def test_training_commit_requires_exact_weighted_sum(self):
        ds, n = "BreastMNIST", 10
        sites = [(x / 546, y, v / 78, z) for x, y, v, z in synthetic(n)]
        head, private = meddata.binary_init(sites, ds, 101)
        expected = reference_trace(sites, ds, 101, 2)
        for t, case in enumerate(("all_on", "drop20"), 1):
            trial = TrainingRound(ds, case, t, sites, head, private)
            proposed = trial.weights @ trial.batch.values
            for bad, count in ((proposed + 1, 546), (proposed, 545)):
                with self.assertRaisesRegex(ValueError, "weighted sum"):
                    trial.commit(bad, {"accepted_weight": count})
                self.assertIsNone(trial.committed)
            row = {"accepted_weight": 546}
            trial.commit(proposed, row)
            head, private = trial.committed
            self.assertEqual(row["before_model"], expected[t-1]["model_hash"])
            self.assertEqual(head_hash(head), expected[t]["model_hash"])
            self.assertEqual(row["accuracy"], expected[t]["accuracy"])

    def test_local_step_waits_for_freeze_and_checks_signature(self):
        ds = "BreastMNIST"
        sites = [(x / 546, y, v / 78, z) for x, y, v, z in synthetic(5)]
        head, private = meddata.binary_init(sites, ds, 101)
        ref = TrainingRound(ds, "all_on", 1, sites, head, private)
        x, y, _, _ = sites[0]
        client = LocalTrainer((x, y, None, None), private[0], ("all_on",))
        keys = [session.Ed25519PrivateKey.generate() for _ in range(2)]
        pk = [k.public_key() for k in keys]
        channel = Mock()
        sid, reg = b"round", b"registry"
        message = (sid, ds, "all_on", 1, ref.weights.tolist(), pack(head))
        channel.recv.return_value = (message, session.signed(keys[1], "train", reg, *message))
        with self.assertRaisesRegex(ValueError, "signature"):
            client.begin(channel, 1, keys[1], pk, reg)
        channel.send.assert_not_called()
        j = ref.batch.profile
        channel.recv.side_effect = [
            (message, session.signed(keys[0], "train", reg, *message)),
            (j, session.signed(keys[0], "profile", reg, sid, j)),
        ]
        meta = client.begin(channel, 1, keys[1], pk, reg)
        self.assertEqual(meta["model_hash"], head_hash(head))
        self.assertEqual(client.encoded, ref.batch.values[0].tolist())
        self.assertIs(client.private, private[0])
        client.freeze()
        for got, expected in zip(client.private, ref.candidates[0], strict=True):
            np.testing.assert_array_equal(got, expected)

    def test_roster_and_isolation_after_abort(self):
        p = session.P
        original = p.U, p.DIM, p.SCALE
        for n in (5, 10, 20):
            self.assertEqual(session.case_parameters("drop20", n), (n, n//5, 0, 0))
            self.assertEqual(session.case_parameters("repair", n), (n, n-3, 1, 0))
        with patch.object(session, "_network") as network:
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with session.transport(1, [None] * 20):
                    self.assertEqual(p.U, tuple(range(1, 21)))
                    with self.assertRaisesRegex(RuntimeError, "separate processes"):
                        with session.transport(1):
                            self.fail("Concurrent sessions shared a roster")
                    p.DIM, p.SCALE = 8, 64
                    raise RuntimeError("abort")
            network.assert_called_once()
        self.assertEqual((p.U, p.DIM, p.SCALE), original)
        self.assertEqual(session.case_parameters("off2", 5), (5, 2, 0, 0))

    def test_standalone_audit(self):
        check = subprocess.run([sys.executable, "-S", "-m", "fedfe", "audit-multiclient"],
                               cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("6 encrypted rounds", check.stdout)

    def test_published_plot_is_reproducible(self):
        src = RESULTS / "multiclient"
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "costs.svg"
            draw(audit(src, published=True), output)
            self.assertEqual(ET.parse(output).getroot().tag, "{http://www.w3.org/2000/svg}svg")
            self.assertEqual(output.read_text(encoding="utf-8"),
                             (src / "costs.svg").read_text(encoding="utf-8"))

    def test_corrupt_results_fail_independently_of_summary(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "run"
            shutil.copytree(RESULTS / "multiclient", folder)
            (folder / "summary.csv").unlink()
            self.assertEqual(len(audit(folder)), 6)
            path = folder / "20" / "rounds.csv"
            rows = read_csv(path)
            for field, value in (("accepted_weight", "545"), ("online", "20"),
                                 ("proof_accepted_ids", "1 2 3 4 5"), ("round_tls_B", "1"),
                                 ("clipped_coordinates", "1"), ("before_model", "0" * 64),
                                 ("accuracy", "0"), ("session_tag", rows[0]["session_tag"])):
                with self.subTest(field=field):
                    with path.open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows([rows[0], {**rows[1], field: value}])
                    with self.assertRaises(ValueError):
                        audit(folder)
