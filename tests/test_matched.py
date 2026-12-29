"""Check proof format compatibility, aggregate endpoints, and measurement provenance."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from fedfe.analysis.matched import ARCHIVE, audit, local, proofs, recovery, sessions
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.crypto import block_proof as reference
from fedfe.recovery import session


class BackendTests(unittest.TestCase):
    def test_backend_selection(self):
        self.assertIs(session.proof_engine("py_ecc"), reference)
        with self.assertRaises(ValueError):
            session.proof_engine("unknown")

    @unittest.skipUnless(find_spec("pyblst"), "Install requirements-matched.txt for native interoperability")
    def test_two_way_interoperability(self):
        native = session.proof_engine("pyblst")
        for mode in reference.MODES:
            with self.subTest(mode=mode):
                pub, key = reference.new_example(3, 2, mode)
                a, p = reference.prove(pub, key, [-31, 0, 31])
                b, q = native.prove(pub, key, [-31, 0, 31])
                self.assertEqual(a, b)
                self.assertEqual(len(p), len(q))
                self.assertTrue(native.verify(pub, a, p))
                self.assertTrue(reference.verify(pub, b, q))
                self.assertTrue(native.verify(pub, b, q))
                self.assertFalse(native.verify(replace(pub, client=4), b, q))
                self.assertFalse(native.verify(pub, b, q[:-1]))
                self.assertFalse(native.verify(pub, b, q[:-1]+bytes([q[-1] ^ 1])))
                self.assertFalse(native.verify(pub, bytes(48)+b[48:], q))
                with self.assertRaises(ValueError):
                    native.prove(pub, key, [0, 32, 0])

    @unittest.skipUnless(find_spec("pyblst"), "Install requirements-matched.txt for native pool")
    def test_native_parallel_check(self):
        native = session.proof_engine("pyblst")
        pub, key = reference.new_example(33, 32)
        packet = native.prove(pub, key, list(range(-16, 17)))
        with session.verification_pool(native, 2) as verifier:
            result = verifier.check([(pub, *packet), (replace(pub, client=8), *packet)], compare=True)
            self.assertEqual(result.checked, (7, 8))
            self.assertEqual(result.accepted, (7,))


class MatchedTests(unittest.TestCase):
    def test_archive(self):
        result = audit()
        self.assertEqual(result["local_sums"], 108)
        self.assertEqual(result["integer_coordinates"], 9504)
        self.assertEqual(result["proof_checks"], 24)
        self.assertEqual(result["tls_sessions"], 8)
        self.assertEqual(result["tls_coordinates"], 416)
        self.assertEqual(result["max_abs_error"], 0)
        self.assertEqual(result["recovery_resends"], 1)
        self.assertEqual(result["training_rounds"], 2)
        dim_rows = read_csv(ARCHIVE / "by_dimension.csv")
        self.assertEqual(len(dim_rows), 12)
        self.assertTrue(all(r["n"] == "9" for r in dim_rows))
        missing = [r for r in read_csv(ARCHIVE / "summary.csv") if r["output"] != "integer"]
        self.assertEqual(len(missing), 12)
        self.assertTrue(all(r["n"] == "0" and r["median_wall_ms"] == "" for r in missing))
        with self.assertRaises(ValueError):
            audit(export=True)

    def test_record_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "test"
            shutil.copytree(ARCHIVE, root)
            cases = [
                (local, "local/sums.csv", [("weight", 1), ("wall_ms", "nan"), ("trial", 9),
                                           ("sum_sha256", "a"*64), ("vector_B", 123)]),
                (proofs, "proof/proofs.csv", [("pyblst_accepted", "False"), ("ciphertext_sha256", "1"*64),
                                               ("py_ecc_ms", 0), ("proof_B", 1)]),
                (sessions, "tls/raw.csv", [("engine", "pyblst"), ("max_abs_error", 1),
                                            ("proof_per_client_B", 1), ("measured_phases_tls_B", 1)]),
                (recovery, "recovery/raw.csv", [("responders", 2), ("resends", 0)])]
            for fn, name, changes in cases:
                path = root / name
                records = read_csv(path)
                for field, wrong in changes:
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        write_csv(path, [dict(records[0], **{field: wrong}), *records[1:]])
                        fn(root)
                write_csv(path, [*records, records[0]])
                with self.assertRaises(ValueError):
                    fn(root)
                write_csv(path, records)
            (root / "summary.csv").write_text("changed\n")
            with self.assertRaises(ValueError):
                audit(root)
            audit(root, export=True)
            self.assertEqual(audit(root), audit())
