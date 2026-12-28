"""Cross-check fixed-update component timings and the separate encrypted fixture runs."""
from importlib.util import find_spec
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from experiments.protocols import fixtures, prepare
from fedfe.analysis.aggregation import ARCHIVE, audit, check_cores, check_fedfe, model
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.crypto.sum_bench import MODES, measure, pack, parameters, words

EXTRAS = all(find_spec(name) for name in ("phe", "gmpy2", "Crypto", "nacl"))


class AggregationTests(unittest.TestCase):
    def test_signed_blocks_and_padding(self):
        weights = [8, 7, 11, 15]
        vectors = [[31, -31, i, 31, 0, -31, -i] for i in range(4)]
        rows = prepare(vectors, weights)
        blocks, decode = pack(rows, weights, (1 << 40) - 1)
        self.assertEqual(len(blocks[0]), 3)
        sums = list(map(sum, zip(*blocks, strict=True)))
        expected = tuple(map(sum, zip(*rows, strict=True)))
        self.assertEqual(decode(sums), expected)
        self.assertEqual(words(rows, False), (expected, 4*7*4))
        for invalid in (sums[:-1], sums+[0], sums[:-1]+[1 << 12]):
            with self.assertRaises(ValueError):
                decode(invalid)
        with self.assertRaises(ValueError):
            pack([[32]]*4, [1]*4, 1 << 32)
        with self.assertRaises(ValueError):
            measure("CryptoFE", rows, weights, None)

    def test_communication_scopes(self):
        estimate = model(5, 160, 60000)
        self.assertEqual(estimate["CryptoFE"], 5*(6144*160+31672))
        self.assertEqual(estimate["BatchCrypt"], 5*(4096*2+2048))
        self.assertEqual(estimate["FedFE"], 8*5*(7680+148960))
        self.assertEqual(estimate["NoEnc"], 32*5*160)
        self.assertEqual(set(estimate), {"CryptoFE", "Masking", "HybridAlpha", "BatchCrypt",
                                        "Lepcat", "NoEnc", "FedFE"})

    @unittest.skipUnless(EXTRAS, "Install requirements-aggregation.txt for live components")
    def test_live_aggregation(self):
        setup = parameters()
        for count, ds in ((4, "BreastMNIST"), (5, "CIFAR-10")):
            fx = fixtures()[ds]
            weights = fx["w"][:count]
            rows = prepare(fx["q"][:count], weights)
            for mode in MODES:
                with self.subTest(ds=ds, mode=mode):
                    elapsed, size = measure(mode, rows, weights, setup)
                    self.assertGreater(elapsed, 0)
                    self.assertGreater(size, 0)

    def test_published_grid_and_missing_measurements(self):
        report = audit()
        self.assertEqual(report["successful_updates"], 600)
        self.assertEqual(report["component_trials"], 3636)
        self.assertEqual(report["integer_coordinates"], 266640)
        self.assertEqual(report["encoded_coordinates"], 53328)
        self.assertEqual((report["tls_sessions"], report["tls_coordinates"]), (6, 528))
        summary = read_csv(ARCHIVE / "summary.csv")
        missing = [r for r in summary if r["mode"] == "CryptoFE"]
        self.assertEqual(len(missing), 18)
        self.assertTrue(all(r["trials"] == "0" and r["median_ms"] == r["vector_B"] == "" for r in missing))
        with self.assertRaises(ValueError):
            audit(export=True)

    def test_bad_records(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            shutil.copytree(ARCHIVE, root)
            p = root / "cores" / "BreastMNIST.csv"
            original = read_csv(p)
            for key, value in (("ns", 0), ("vector_B", 42), ("online", "11110"),
                               ("reference_sha256", "a"*64), ("verified_coordinates", 15),
                               ("position", 2), ("mode", "CryptoFE"), ("scale", 999)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    write_csv(p, [dict(original[0], **{key: value}), *original[1:]])
                    check_cores(root)
            write_csv(p, original[:-1])
            with self.assertRaises(ValueError):
                check_cores(root)
            write_csv(p, original)
            (root / "summary.csv").write_text("bad\n")
            with self.assertRaises(ValueError):
                audit(root)
            audit(root, export=True)
            self.assertEqual(audit(root), audit())
            raw = root / "fedfe" / "raw.csv"
            rows = read_csv(raw)
            rows[0]["max_abs_error"] = "1"
            write_csv(raw, rows)
            with self.assertRaises(ValueError):
                check_fedfe(root / "fedfe")
