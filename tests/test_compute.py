"""Scheduling checks without data downloads or expensive benchmark reruns."""
from concurrent.futures import ThreadPoolExecutor
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from fedfe.analysis.compute import METRICS, audit, schedule, summarize
from fedfe.analysis.multiclient import read_csv
from fedfe.crypto.verification import ProofVerifier
from fedfe.paths import RESULTS, ROOT
from fedfe.recovery.admission import active_ns, admit


def packet(i):
    return i, (1000).to_bytes(8, "big")


def channels():
    peers = {i: Mock() for i in (1, 2, 3)}
    for i, ch in peers.items():
        ch.recv.return_value = packet(i)
    return peers


def prepare(i, data):
    return data, (SimpleNamespace(client=i), b"ciphertext", b"proof")


class AdmissionTests(unittest.TestCase):
    def test_merged_intervals_and_overlap(self):
        spans = [(22, 24), (7, 10), (8, 9), (8, 14), (17, 22)]
        self.assertEqual(active_ns(spans), 14)
        self.assertEqual(active_ns(spans, 8), 1)
        self.assertEqual(active_ns(spans, 16), 7)
        self.assertEqual(active_ns(spans, 23), 13)
        self.assertEqual(active_ns([], 10), 0)

    def test_pipeline_authenticates_before_dispatch_and_preserves_order(self):
        ch, gate, authenticated = channels(), Event(), set()

        def wait_for_another_client():
            if not gate.wait(5):
                raise TimeoutError("All uploads were awaited before the first job")
            return packet(1)

        def authenticate(i, data):
            authenticated.add(i)
            return prepare(i, data)

        def verify(pub, ciphertext, proof):
            self.assertIn(pub.client, authenticated)
            self.assertEqual((ciphertext, proof), (b"ciphertext", b"proof"))
            gate.set()
            return True

        ch[1].recv.side_effect = wait_for_another_client
        row = {}
        with ThreadPoolExecutor(2) as pool:
            packages, _ = admit(ch, ch, ProofVerifier(verify, 2, pool), authenticate, "pipeline", row)
        self.assertEqual(list(packages), [1, 2, 3])
        self.assertEqual(row["proof_accepted_ids"], "1 2 3")
        self.assertGreater(row["early_checks"], 0)
        self.assertGreater(row["proof_overlap_ms"], 0)

    def test_batch_waits_and_all_failures_abort(self):
        ch = channels()

        def batch_verify(*args):
            self.assertTrue(all(c.recv.called for c in ch.values()))
            return True

        with ThreadPoolExecutor(2) as pool:
            row = {}
            admit(ch, ch, ProofVerifier(batch_verify, 2, pool), prepare, "batch", row)
            self.assertEqual(row["proof_overlap_ms"], 0)
            for mode in ("batch", "pipeline"):
                for decision in (False, None, 1, RuntimeError("worker")):
                    verifier = ProofVerifier(Mock(side_effect=decision) if isinstance(decision, Exception)
                                             else Mock(return_value=decision), 2, pool)
                    row = {}
                    with self.subTest(mode=mode, decision=decision), self.assertRaises((ValueError, RuntimeError)):
                        admit(ch, ch, verifier, prepare, mode, row)
                    self.assertNotIn("proof_accepted_ids", row)
                verify = Mock(return_value=True)
                verifier = ProofVerifier(verify, 2, pool)
                with self.assertRaisesRegex(ValueError, "auth"):
                    admit(ch, ch, verifier, Mock(side_effect=ValueError("auth")), mode, {})
                verify.assert_not_called()
                with self.assertRaisesRegex(ValueError, "identity"):
                    admit(ch, ch, verifier, lambda i, data: prepare(0, data), mode, {})
                verify.assert_not_called()
                with self.assertRaises(ValueError):
                    admit(ch, (1, 1), verifier, prepare, mode, {})


class ComputeTests(unittest.TestCase):
    def test_balance_warmup_and_paired_sample_variation(self):
        for count in (0, -2, 1, 3, True):
            with self.assertRaises(ValueError):
                list(schedule(count))
        plan = list(schedule(2))
        self.assertEqual(plan, [(0, "batch"), (1, "batch"), (1, "pipeline"),
                                (2, "pipeline"), (2, "batch")])
        rows = [dict(pair=pair, admission=mode, **dict.fromkeys(METRICS, value))
                for (pair, mode), value in zip(plan, (999., 10., 8., 14., 12.), strict=True)]
        stats, pairs = summarize(rows)
        first = stats[0]
        self.assertEqual(first["pairs"], 2)
        self.assertEqual(first["batch_mean_ms"], 11)
        self.assertEqual(first["pipeline_mean_ms"], 11)
        self.assertAlmostEqual(first["saved_sd_ms"], math.sqrt(8))
        self.assertEqual(first["pipeline_lower_pairs"], 1)
        self.assertEqual([r["saved_ms"] for r in pairs if r["metric"] == METRICS[0]], [2, -2])

    def test_stdlib_cli_export(self):
        with tempfile.TemporaryDirectory() as td:
            plot = Path(td) / "compute.svg"
            result = subprocess.run([sys.executable, "-S", "-m", "fedfe", "audit-compute",
                                     "--export", td, "--plot", str(plot)], cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("4 pairs", result.stdout)
            self.assertEqual(plot.read_bytes(), (RESULTS / "compute" / plot.name).read_bytes())
            for name in ("summary.csv", "paired.csv"):
                self.assertEqual(read_csv(Path(td) / name), read_csv(RESULTS / "compute" / name))

    def test_corrupt_sessions_fail_without_saved_summary(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "rerun"
            shutil.copytree(RESULTS / "compute", folder)
            for name in ("summary.csv", "paired.csv"):
                (folder / name).unlink()
            path = folder / "sessions.csv"
            rows = read_csv(path)
            audit(folder)
            for field, value in (("admission", "pipeline"), ("pair", "4"), ("warmup", "True"),
                                 ("session_tag", rows[0]["session_tag"]), ("max_abs_error", "1"),
                                 ("proof_overlap_ms", "1"), ("proof_cpu_ms", "nan"),
                                 ("admission_ms", "1"), ("after_model", "0"*64)):
                with self.subTest(field=field):
                    with path.open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows([rows[0], {**rows[1], field: value}, *rows[2:]])
                    with self.assertRaises(ValueError):
                        audit(folder)
