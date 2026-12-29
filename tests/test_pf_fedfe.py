"""PF-FedFE is a public-data simulation, isolated from the original crypto backend."""
from hashlib import sha256
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.exceptions import InvalidTag

from experiments.protocols import fixtures
from fedfe.analysis import pf_fedfe as report
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.crypto import pf_fedfe as pf

EXTRAS = all(find_spec(name) for name in ("phe", "gmpy2", "Crypto"))


class PFTests(unittest.TestCase):
    def test_input_checks(self):
        w = [1, 2, 3, 4, 5]
        q = [[-31, 31]*8 for _ in w]
        self.assertEqual(pf.checked_rows(q, w)[-1][:2], (-155, 155))
        for x in (-32, 32, True, 1.5):
            q[2][0] = x
            with self.subTest(x=x), self.assertRaises(ValueError):
                pf.checked_rows(q, w)
        q[2][0] = 0
        for weights in (w[:4], [0]*5, [False]*5, [2**30]*5):
            with self.assertRaises(ValueError):
                pf.checked_rows(q, weights)
        with self.assertRaises(ValueError):
            pf.checked_rows([row[:-1] for row in q], w)
        for live in ((0, 0, 2), (0, 1, 5), (1, True, 2)):
            with self.assertRaises(ValueError):
                pf.FrozenRelease(bytes(32), live, False)

    def test_manifest_binding(self):
        fields = ["0"*64, 1, [1, 2, 3, 4, 5], 128, 16, 2**2047+1]
        expected = pf.context_digest(*fields)
        for index, alt in enumerate(("a"*64, 2, [2, 1, 3, 4, 5], 64, 160, 2**2047+3)):
            args = fields.copy()
            args[index] = alt
            self.assertNotEqual(pf.context_digest(*args), expected)

    @unittest.skipUnless(EXTRAS, "Install requirements-aggregation.txt")
    def test_every_responder_subset(self):
        context = sha256(b"test").digest()
        for count in range(6):
            for live in combinations(range(5), count):
                group = pf.kernel.Cohort(5, release_context=context)
                gate = pf.FrozenRelease(context, live, False)
                args = (group, [[1]]*5, [2]*5)
                if count < 3:
                    with patch.object(pf.kernel, "combine", side_effect=AssertionError):
                        self.assertIsNone(gate.collect(*args))
                    self.assertEqual(gate.returned, 0)
                else:
                    self.assertEqual(gate.collect(*args), group.noise)
                    self.assertEqual(gate.recovered, 5-count)
                with self.assertRaises(ValueError):
                    gate.collect(*args)

    @unittest.skipUnless(EXTRAS, "Install requirements-aggregation.txt")
    def test_packet_rejection_and_final_stop(self):
        ctx = bytes(32)
        group = pf.kernel.Cohort(5, release_context=ctx)
        gate = pf.FrozenRelease(ctx, (0, 1, 2), True)
        packet = group.packets[3, 0]
        group.packets[3, 0] = packet[:-1]+bytes([packet[-1] ^ 1])
        with self.assertRaises(InvalidTag):
            gate.collect(group, [[1]]*5, [2]*5)
        group.packets[3, 0] = packet
        with self.assertRaises(ValueError):
            gate.collect(group, [[1]]*5, [2]*5)

    @unittest.skipUnless(EXTRAS, "Install requirements-aggregation.txt")
    def test_packed_signed_endpoints(self):
        n = pf.kernel.parameters()[0]
        fx = fixtures()["MNIST"]
        q = [[(-1)**i*31, 0, 31, -31]*40 for i in range(5)]
        for case in ("repair", "stop"):
            z, r = pf.aggregate(q, fx["w"], n, model=fx["model_hash"], step=1, scale=512,
                                case=case, rotation=3)
            self.assertEqual(r["vector_B"], 5120)
            if case == "repair":
                self.assertEqual(z, tuple(sum(w*x for w, x in zip(fx["w"], col)) for col in zip(*q)))
                self.assertEqual((r["responses"], r["resends"]), (3, 1))
            else:
                self.assertIsNone(z)
                self.assertEqual(r["responses"], 0)


class PFArchiveTests(unittest.TestCase):
    def test_archive(self):
        out = report.audit()
        self.assertEqual((out["pf_attempts"], out["released"], out["threshold_stops"]), (90, 72, 18))
        self.assertEqual(out["coordinates"], 6336)
        self.assertEqual(out["training_updates"], 50)
        self.assertEqual(out["unique_pf_tags"], 140)
        with self.assertRaises(ValueError):
            report.audit(export=True)

    def test_inconsistent_inputs(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp)/"study"
            shutil.copytree(report.ARCHIVE, copy)
            for arm, case, field, change in (
                    ("reference", "", "key_checks", "1"),
                    ("candidate", "stop", "sum_sha256", "0"*64),
                    ("candidate", "stop", "responses", "2"),
                    ("candidate", "repair", "resends", "0"),
                    ("candidate", "off2", "recovered_seeds", "0"),
                    ("candidate", "online", "sum_sha256", "1"*64),
                    ("candidate", "online", "vector_B", "0"),
                    ("training", "off1", "after", "1"*64),
                    ("training", "repair", "clipped", "1")):
                path = copy/arm/"raw.csv"
                original = path.read_bytes()
                rows = read_csv(path)
                row = next(r for r in rows if not case or r["case"] == case)
                row[field] = change
                write_csv(path, rows)
                with self.subTest(field=field, case=case), self.assertRaises(ValueError):
                    report.audit(copy, export=True)
                path.write_bytes(original)
            (copy/"summary.csv").write_bytes(b"stale")
            with self.assertRaises(ValueError):
                report.audit(copy)
            report.audit(copy, export=True)
            self.assertEqual(report.audit(copy), report.audit())
