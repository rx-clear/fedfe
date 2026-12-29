"""Recompute the experiment reports without writing to the tracked experiment snapshots."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from fedfe.paths import RESULTS
from experiments import protocols


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from fedfe.analysis import (
        aggregation, analyse, analysis_compare, ciphertext, compute, convergence, directory, dropaudit, dropout_grid, fixed_updates,
        matched, multiclient, pf_fedfe, retryaudit, scaling,
        verification, verify, worker_grid,
    )

    cases = ("dynamic", "baselines", "dropout", "retry", "recovery")
    with tempfile.TemporaryDirectory(prefix="fedfe-audit-") as folder:
        root = Path(folder)
        for name in cases:
            shutil.copytree(RESULTS / name, root / name)
            (root / name / "audit.json").unlink(missing_ok=True)
        verify.audit(root / "dynamic", RESULTS / "fixed")
        analysis_compare.report(root / "baselines")
        dropaudit.audit(root / "dropout", analysis_compare.TASKS)
        retryaudit.retry_audit(root / "retry", root / "dropout")
        analyse.analyse(root / "recovery", None)
        for name in cases:
            record = json.loads((root / name / "audit.json").read_text(encoding="utf-8"))
            old = json.loads((RESULTS / name / "audit.json").read_text(encoding="utf-8"))
            if record.get("status") != "PASS" or record != old:
                raise ValueError(f"Audit differs from the checked-in reference: {name}")
            print(f"PASS {name}")
        verification.audit(RESULTS / "verification")
        print("PASS verification")
        scaling.audit(RESULTS / "scaling")
        print("PASS scaling")
        multiclient.audit(RESULTS / "multiclient", published=True)
        print("PASS multiclient")
        directory.audit(RESULTS / "directory")
        print("PASS directory")
        compute.audit(RESULTS / "compute", published=True)
        print("PASS compute")
        worker_grid.audit(RESULTS / "worker_grid", published=True)
        print("PASS worker_grid")
        dropout_grid.audit(RESULTS / "dropout_grid", published=True)
        print("PASS dropout_grid")
        convergence.audit(RESULTS / "convergence", published=True)
        print("PASS convergence")
        fixed_updates.audit()
        print("PASS fixed_updates")
        protocols.audit()
        print("PASS protocols")
        aggregation.audit()
        print("PASS aggregation")
        matched.audit()
        print("PASS matched")
        ciphertext.audit()
        print("PASS ciphertext")
        pf_fedfe.audit()
        print("PASS pf-fedfe")
