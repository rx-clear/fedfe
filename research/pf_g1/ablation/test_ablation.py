"""Offline regression checks, including invalid temporary copies of public records."""
import shutil
import tempfile
import unittest
from pathlib import Path

from common import HERE, read, save
from analyze import analyze, payload


class AblationTest(unittest.TestCase):
    def test_archive(self):
        tables = analyze(HERE/"results")
        self.assertEqual(sum(r["rounds"] for r in tables["summary.csv"]), 27000)
        self.assertEqual(len(tables["sessions.csv"]), 90)
        self.assertEqual((sum(payload(5)), sum(payload(4))), (80400,63952))

    def test_bad_rows(self):
        changes = (
            ("training", "accuracy", "-1", lambda r: True),
            ("training", "retries", "1", lambda r: r["case"] == "clean"),
            ("training", "path", "different", lambda r: r["case"] == "clean" and r["arm"] == "review"),
            ("retries", "final", "64", lambda r: True),
            ("crypto/attempts", "sent", "4", lambda r: r["outcome"] == "retry"),
            ("crypto/attempts", "delta", "changed", lambda r: r["arm"] == "review"),
            ("crypto/attempts", "proof_B", "0", lambda r: True),
        )
        for name, column, value, choose in changes:
            with self.subTest(column=column), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)/"run"
                shutil.copytree(HERE/"results", root)
                path = root/(name+".csv")
                rows = read(path)
                next(r for r in rows if choose(r))[column] = value
                path.unlink()
                save(path,rows)
                with self.assertRaises(ValueError):
                    analyze(root)


if __name__ == "__main__":
    unittest.main()
