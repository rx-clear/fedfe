"""Public test cases for ordered, fail-closed range proof verification."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from fedfe.crypto import block_proof as bp
from fedfe.crypto.verification import ProofVerifier, verification_pool
from fedfe.paths import ROOT


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        public, key = bp.new_example(1)
        public = replace(public, client=4)
        cipher, proof = bp.prove(public, key, (-3,))
        cls.good = (public, cipher, proof)
        cls.other = (replace(public, client=2), cipher, proof)

    def test_real_parallel_proofs_order_and_reuse(self):
        with verification_pool(bp, 2) as verifier:
            # A valid proof is accepted only under the original public statement.
            result = verifier.check((self.good, self.other), compare=True, serial_first=True)
            self.assertEqual(result.checked, (4, 2))
            self.assertEqual(result.accepted, (4,))
            self.assertEqual(result.order, "serial,parallel")
            metrics = result.metrics()
            self.assertGreater(metrics["proof_verification_ms"], 0)
            self.assertAlmostEqual(metrics["proof_speedup"],
                                   metrics["proof_serial_ms"] / metrics["proof_verification_ms"])
            pub, ct, proof = self.other
            rerun = verifier.check(((pub, ct, proof[:-1]), self.good), compare=True)
            self.assertEqual(rerun.checked, (2, 4))
            self.assertEqual(rerun.accepted, (4,))
            self.assertEqual(rerun.order, "parallel,serial")

    def test_serial_does_not_spawn_workers_or_invent_a_speedup(self):
        with verification_pool(bp) as verifier:
            self.assertIsNone(verifier.pool)
            result = verifier.check([self.good])
            self.assertEqual(result.accepted, (4,))
            self.assertEqual(result.metrics()["proof_serial_ms"], "")
            self.assertEqual(result.metrics()["proof_speedup"], "")
            self.assertEqual(verifier.check([]).accepted, ())
            with self.assertRaises(ValueError):
                verifier.check([self.good], compare=True)
            with self.assertRaises(ValueError):
                verifier.check([self.good, self.good])

    def test_failed_or_inconsistent_workers_abort_the_batch(self):
        pool = Mock()
        verifier = ProofVerifier(bp.verify, 2, pool)
        pool.map.side_effect = RuntimeError("worker failed")
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            verifier.check([self.good])
        pool.map.side_effect = None
        for decisions in ([], [None], [1], [True, False]):
            pool.map.return_value = decisions
            with self.subTest(decisions=decisions), self.assertRaises(RuntimeError):
                verifier.check([self.good])
        pool.map.return_value = [False]
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            verifier.check([self.good], compare=True)

    def test_worker_bounds(self):
        for count in (True, 0, -1, 1.2, 6):
            with self.subTest(count=count), self.assertRaises(ValueError):
                with verification_pool(bp, count):
                    self.fail("Invalid worker count accepted")

    def test_cli_rejects_inapplicable_options_before_creating_outputs(self):
        with tempfile.TemporaryDirectory() as work:
            for args in (["legacy", "crypto", "--compare-verification"],
                         ["recovery", "--verify-workers", "2"]):
                result = subprocess.run(
                    [sys.executable, "-m", "fedfe", *args, "--out", str(Path(work) / "out")],
                    cwd=ROOT, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--verify-workers", result.stderr)
            self.assertEqual(list(Path(work).iterdir()), [])


class VerificationAuditTests(unittest.TestCase):
    def test_offline_comparison_and_tampering(self):
        import csv
        from shutil import copytree

        from fedfe.analysis.verification import audit, paired_rounds
        from fedfe.paths import RESULTS

        source = RESULTS / "verification"
        report = audit(source)
        self.assertEqual(report["paired_rounds"], 2)
        self.assertEqual(report["tls_verified_coordinates"], 64)
        self.assertEqual(report["retransmission_extra_bytes"], 193)
        with tempfile.TemporaryDirectory() as root:
            folder = copytree(source / "paired", Path(root) / "paired")
            path = folder / "crypto_rounds.csv"
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            for field, value in (("proof_speedup", "0"), ("proof_order", "serial"),
                                 ("proof_accepted_ids", "1 2 3 4 5"), ("max_abs_error", "1")):
                with path.open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows([rows[0], dict(rows[1], **{field: value})])
                with self.subTest(field=field), self.assertRaises(ValueError):
                    paired_rounds(folder)
