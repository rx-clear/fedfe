"""Functional equivalence and recorded evidence for server-side aggregation."""
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from fedfe.analysis.ciphertext import ARCHIVE, audit
from fedfe.analysis.analyse import check_sum_times, check_session, read_sessions, FX
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.crypto import block_proof as bp, ciphertext_sum as sums, protocol as p


class CiphertextTests(unittest.TestCase):
    def setUp(self):
        self.weights = {2: 7, 1: 3}
        self.uploads = {1: bp.pt(bp.G1) + bp.pt(bp.Z1),
                        2: bp.pt(bp.mul(bp.G1, 2)) + bp.pt(bp.mul(bp.G1, 3))}

    def exercise(self, name):
        actual, timing = sums.weighted_sum(self.uploads, self.weights, 2, name, p, bp)
        check_sum_times(timing)
        self.assertEqual(tuple(map(bp.pt, actual)), tuple(bp.pt(bp.mul(bp.G1, v)) for v in (17, 21)))
        for packet in (self.uploads[2][:-1], self.uploads[2]+b'!', bytes(48)+self.uploads[2][48:]):
            with self.subTest(backend=name, length=len(packet)), self.assertRaises(ValueError):
                sums.weighted_sum({**self.uploads, 2: packet}, self.weights, 2, name, p, bp)
        return tuple(map(bp.pt, actual))

    def test_reference(self):
        self.exercise("py_ecc")
        for weights in ({1: 1}, {1: 0, 2: 1}, {1: True, 2: 1}, {1: -1, 2: 2}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                sums.weighted_sum(self.uploads, weights, 2, "py_ecc", p, bp)
        for name, module in (("unknown", bp), ("pyblst", p)):
            with self.assertRaises(ValueError):
                sums.select(name, module)

    @unittest.skipUnless(find_spec("pyblst"), "Install pyblst for native ciphertext checks")
    def test_interoperability(self):
        self.assertEqual(self.exercise("py_ecc"), self.exercise("pyblst"))

    def test_server_pool_order(self):
        points = tuple(p.mul(p.G1, x) for x in (3, 1, 2))
        bases = ((p.G1, p.G1),)*len(points)
        key = (p.G2, p.G2)
        expected = sums.pair_authorized_sum(points, bases, key, 1, p)
        self.assertNotEqual(expected[0], expected[1])
        self.assertEqual(sums.pair_authorized_sum(points, bases, key, 2, p), expected)
        with self.assertRaises(ValueError):
            sums.pair_authorized_sum(points, bases[:-1], key, 2, p)
        for n in (0, 6, True, 1.5):
            with self.assertRaises(ValueError):
                sums.check_workers(n, p)
        with self.assertRaises(ValueError):
            sums.check_workers(2, bp)

    def test_cli_rejects_inapplicable_flags(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "unused"
            for option, value in (("--pairing-workers", "2"), ("--sum-backend", "pyblst")):
                result = subprocess.run([sys.executable, "-m", "fedfe", "recovery", "--out", str(dest),
                                         option, value], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn("requires --full", result.stderr)
                self.assertFalse(dest.exists())


class ArchiveTests(unittest.TestCase):
    def test_summary(self):
        report = audit()
        for field, expected in dict(status="PASS", full_sessions=18, warmups=2, matched_batches=12,
                                    matched_points=1056, verified_coordinates=1584, training_rounds=9,
                                    max_abs_error=0).items():
            self.assertEqual(report[field], expected)
        with self.assertRaises(ValueError):
            audit(export=True)

    def test_threshold_stop(self):
        rows = read_sessions(ARCHIVE.parent / "recovery" / "recovery" / "raw.csv")
        stopped = next(r for r in rows if r["case"] == "off3")
        stopped.update(sum_backend="pyblst", pairing_workers="4", verify_workers="1",
                       proof_checked_ids="1 2 3 4 5", proof_accepted_ids="1 2 3 4 5",
                       proof_order="serial", proof_verification_ms=1.0, verification_and_freeze_ms=2.0)
        stopped.update(dict.fromkeys(sums.STAGES, ""))
        fixture = FX[stopped["dataset"]]
        args = ((5, 3, 0, 0), fixture["dim"], fixture["w"], True, 1)
        check_session(stopped, *args)
        for field in sums.STAGES:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_session({**stopped, field: 0.1}, *args)

    def test_offline_checks(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "copy"
            shutil.copytree(ARCHIVE, copy)
            for file, field, value in (("raw.csv", "matched_points", "0"),
                                       ("raw.csv", "coordinates_checked", "15"),
                                       ("raw.csv", "ct_sum_ms", "0"),
                                       ("raw.csv", "replay_ct_sum_ms", "nan"),
                                       ("raw.csv", "sum_backend", "invalid"),
                                       ("raw.csv", "pairing_ms", "inf"),
                                       ("pool/raw.csv", "pairing_workers", "1"),
                                       ("pool/raw.csv", "max_abs_error", "1"),
                                       ("training/pool/5/rounds.csv", "after_model", "0"*64)):
                path = copy / file
                original = path.read_bytes()
                rows = read_csv(path)
                rows[-1][field] = value
                write_csv(path, rows)
                # Re-export to check the underlying constraints independently of the file hashes.
                with self.subTest(file=file, field=field), self.assertRaises(ValueError):
                    audit(copy, export=True)
                path.write_bytes(original)
            for name in ("timing.svg", "summary.csv", "audit.json"):
                (copy / name).write_bytes(b"stale")
                with self.subTest(artifact=name), self.assertRaises(ValueError):
                    audit(copy)
                audit(copy, export=True)
                self.assertEqual((copy / name).read_bytes(), (ARCHIVE / name).read_bytes())
            shutil.rmtree(copy / "training")
            with self.assertRaises(ValueError):
                audit(copy, export=True)
            (copy / "training.csv").unlink()
            self.assertEqual(audit(copy, export=True)["training_rounds"], 0)
            self.assertFalse((copy / "training.csv").exists())
            audit(copy)
