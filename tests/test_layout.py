"""Source-checkout integration tests. No network or image downloads."""
import csv
import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.compat import install, launchers
from fedfe.analysis.workspace import analysis_dir
from fedfe.cli import COMMANDS
from fedfe.paths import CONFIGS, RESULTS, ROOT
from fedfe.sources import MODULES, prepare


class LayoutTests(unittest.TestCase):
    def test_command_modules(self):
        for command, (name, _) in COMMANDS.items():
            with self.subTest(command=command):
                self.assertTrue(callable(importlib.import_module(name).main))

    def test_source_manifest(self):
        prepare(MODULES)
        for spec in MODULES.values():
            module = importlib.import_module(spec["module"])
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(ROOT / "fedfe"))

    def test_reference_partitions(self):
        fixtures = json.loads((CONFIGS / "fixtures.json").read_text(encoding="utf-8"))
        for dataset, fixture in fixtures.items():
            with self.subTest(dataset=dataset):
                folder = RESULTS / "dynamic" / dataset
                with (folder / "sites.csv").open(encoding="utf-8-sig") as f:
                    rows = [r for r in csv.DictReader(f) if int(r["seed"]) == fixture["seed"]]
                weights = {int(r["client"]): int(r["n_train"]) for r in rows}
                self.assertEqual(weights, dict(enumerate(fixture["w"], 1)))
                for name in ("runs.csv", "rounds.csv", "FINISHED.txt"):
                    self.assertTrue((folder / name).is_file())

    def test_immutable_snapshot_and_custom_run(self):
        with analysis_dir(None, "recovery") as work:
            self.assertNotEqual(work, RESULTS / "recovery")
            self.assertTrue((work / "recovery" / "raw.csv").is_file())
        self.assertFalse(work.exists())
        with tempfile.TemporaryDirectory() as td:
            with analysis_dir(Path(td), "recovery") as work:
                self.assertEqual(work, Path(td).resolve())

    def test_standalone_analysis(self):
        # -S removes site-packages. The historical recovery audit only needs stdlib.
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        result = subprocess.run([sys.executable, "-S", "-m", "fedfe", "analyse"],
                                cwd=ROOT, env=env, text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("'status': 'PASS'", result.stdout)
        reference = json.loads((RESULTS / "recovery" / "audit.json").read_text(encoding="utf-8"))
        self.assertIn(f"'full_runs': {reference['full_runs']}", result.stdout)

    def test_optional_compatibility(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bench.py").write_text("custom entry", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                install(root)
            self.assertEqual(list(root.iterdir()), [root / "bench.py"])
            (root / "bench.py").unlink()
            install(root)
            install(root)
            for stem, text in launchers():
                path = root / (stem + ".py")
                self.assertEqual(path.read_text(encoding="utf-8"), text)
                compile(text, str(path), "exec")
