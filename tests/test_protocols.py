"""Validate the aggregation microbenchmarks without downloading datasets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.protocols import MODES, audit, prepare, run, trial
from fedfe.analysis.scaling import read_csv, write_csv


class ProtocolTests(unittest.TestCase):
    def test_signed_values_weights_and_lengths(self):
        rows = prepare([[4, -3], [-1, 0], [-3, -2]], [1, 2, 3])
        for mode in MODES:
            result, stats = trial(rows, mode)
            self.assertEqual(result, (-7, -9))
            self.assertEqual(stats["upload_B"], 24)
            self.assertEqual(stats["public_key_B"], 0 if mode == "NoEnc" else 288)
        with self.assertRaises(ValueError):
            prepare([[2**30], [2**30]], [1, 1])
        with self.assertRaises(ValueError):
            prepare([[1], [0, 1]], [1, 1])
        with self.assertRaises(ValueError):
            trial(rows, "Unimplemented")

    def test_archived_and_live_results(self):
        self.assertEqual(audit(), dict(status="PASS", groups=24, trials=720, checked_coordinates=63360))
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "trial"
            run(out, 2)
            self.assertEqual(audit(out)["trials"], 48)
            path = out / "samples.csv"
            rows = read_csv(path)
            for column, wrong in (("sum_sha256", "bad"), ("upload_B", 0), ("clients_ns", -1)):
                changed = rows.copy()
                changed[0] = {**rows[0], column: wrong}
                write_csv(path, changed)
                with self.assertRaises(ValueError):
                    audit(out)
            write_csv(path, rows[:-1])
            with self.assertRaises(ValueError):
                audit(out)
