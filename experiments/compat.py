"""Create optional launchers for pre-migration shell commands without replacing any files."""
import argparse
from pathlib import Path

from fedfe.cli import COMMANDS
from fedfe.paths import ROOT

OLD_SCRIPTS = {
    "train_dynamic": "dynamic", "train_fixed": "fixed", "prepare": "prepare",
    "compare": "baselines", "droptrain": "dropout", "drop_retry": "retry",
    "bench": "recovery", "fixture": "fixtures", "verify": "verify",
    "analyse": "analyse", "analysis_compare": "audit-baselines",
    "dropaudit": "audit-dropout", "retryaudit": "audit-retry",
    "reproduce": "reproduce", "source": "source", "report": "report",
}
OLD_TESTS = ("test_compare", "test_model", "test_training", "test_dropout", "test_wire")


def launchers():
    for name, command in OLD_SCRIPTS.items():
        module, _ = COMMANDS[command]
        yield name, (f'from {module} import main\n\n'
                     'if __name__ == "__main__":\n    main()\n')
    yield "block_proof", ('import runpy\n\nif __name__ == "__main__":\n'
                          '    runpy.run_module("fedfe.crypto.block_proof", run_name="__main__")\n')
    for name in OLD_TESTS:
        # Running discovery must not load the same test suite twice.
        yield name, (f'import unittest\nfrom tests import {name} as suite\n\n'
                     'def load_tests(loader, tests, pattern):\n'
                     '    return tests if pattern else loader.loadTestsFromModule(suite)\n\n'
                     'if __name__ == "__main__":\n    unittest.main(module=suite)\n')


def install(root: Path):
    files = {root / (name + ".py"): text for name, text in launchers()}
    for path, text in files.items():
        if path.is_symlink() or (path.exists() and path.read_text(encoding="utf-8") != text):
            raise FileExistsError(f"Existing file, left untouched: {path}")
    for path, text in files.items():
        if not path.exists():
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    install(ROOT)
    print("Local compatibility launchers ready in", ROOT)
