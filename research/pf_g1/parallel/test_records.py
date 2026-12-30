"""Fast checks of report consistency, using temporary copies. No cryptographic material."""
import tempfile
from pathlib import Path
import csv
import shutil
import unittest

from check_parallel import check_bench, check_runs, read, save


class Records(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)/"samples"
        shutil.copytree(Path(__file__).parent/"results", self.root)

    def audit(self):
        summary, _, _, seen=check_bench(self.root)
        return summary,check_runs(self.root,seen)

    def test_replay(self):
        bench,reg=self.audit()
        self.assertEqual((bench["rounds"],bench["coordinates"],reg["checkpoints"]), (48,4224,150))

    def test_inconsistent_fields_are_detected(self):
        for name,key,wrong in (("measures/raw","admitted","1"),("measures/raw","proof_B","0"),
                               ("measures/raw","sum_sha256","bad"),("checks/training","after","bad"),
                               ("checks/review","sent","2"),("checks/faults","outcome","wrong"),
                               ("checks/cross","parallel","9")):
            with self.subTest(table=name,key=key):
                p=self.root/(name+".csv")
                backup=p.read_bytes()
                rows=read(p)
                rows[0][key]=wrong
                save(p,rows)
                with self.assertRaises(ValueError):
                    self.audit()
                p.write_bytes(backup)

    def test_repeat_is_required(self):
        p=self.root/"measures/raw.csv"
        save(p,read(p)[:-1])
        with self.assertRaises(ValueError):
            self.audit()


if __name__=="__main__":
    unittest.main()
