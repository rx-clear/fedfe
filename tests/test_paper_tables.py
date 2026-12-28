"""Paper labels must never change training data or conflate the dynamic variants."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from fedfe.analysis.scaling import read_csv
from fedfe.paths import RESULTS, ROOT


class PaperTableTests(unittest.TestCase):
    def test_only_method_labels_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tables"
            cmd = [sys.executable, "-S", "-m", "fedfe", "paper-tables", "--out", str(out)]
            subprocess.run(cmd, cwd=ROOT, check=True)
            self.assertEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 2)
            for name in ("dynamic", "baselines", "dropout", "convergence"):
                with self.subTest(study=name):
                    source = read_csv(RESULTS / name / "summary.csv")
                    original = "dynamic5" if name == "dynamic" else "Dynamic5"
                    self.assertIn(original, {row["method"] for row in source})
                    for row in source:
                        if row["method"] == original:
                            row["method"] = "FedFE (Ours)"
                    path = out / f"{name}.csv"
                    self.assertEqual(read_csv(path), source)
                    self.assertEqual(path.read_bytes(), (RESULTS / "paper" / path.name).read_bytes())

    def test_legend_and_six_panel_labels(self):
        for name in ("curves.svg", "by_rate.svg"):
            with self.subTest(plot=name):
                root = ET.parse(RESULTS / "convergence" / name)
                labels = [node.text for node in root.findall(".//{*}text")]
                self.assertIn("明文模拟", " ".join(labels))
                self.assertNotIn("dynamic5", " ".join(labels).lower())
                for method in ("FedAvg", "FedProx", "FedRep", "FedFE (Ours)"):
                    self.assertEqual(labels.count(method), 1)
                    self.assertEqual(sum(label.startswith(method + " ") for label in labels), 6)
