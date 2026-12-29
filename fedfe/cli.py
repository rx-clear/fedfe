"""Dispatch without importing training or crypto dependencies for offline analysis."""
import argparse
import sys
from importlib import import_module

COMMANDS = {
    "prepare": ("experiments.prepare", "Verify or download public datasets"),
    "source": ("fedfe.sources", "Verify the backend source manifest"),
    "dynamic": ("experiments.train_dynamic", "Train with dynamic range selection"),
    "fixed": ("experiments.train_fixed", "Train fixed-scale reference models"),
    "baselines": ("experiments.compare", "Compare six training methods"),
    "dropout": ("experiments.droptrain", "Measure availability before training"),
    "convergence": ("experiments.convergence", "Trace paired learning curves and model payloads under dropout"),
    "audit-convergence": ("fedfe.analysis.convergence", "Audit per-contact accuracy, completion and payloads"),
    "paper-tables": ("fedfe.analysis.paper_tables", "Export plaintext training tables with paper labels"),
    "ciphertext": ("experiments.ciphertext", "Compare weighted ciphertext sums on authenticated TLS inputs"),
    "audit-ciphertext": ("fedfe.analysis.ciphertext", "Verify paired ciphertext sums, timings and traffic"),
    "matched": ("experiments.matched", "Time local integer sums, paired proof engines and TLS sessions"),
    "audit-matched": ("fedfe.analysis.matched", "Check the matched aggregation and proof benchmark"),
    "aggregation": ("experiments.aggregation_study", "Benchmark matched sums after 50 successful updates"),
    "audit-aggregation": ("fedfe.analysis.aggregation", "Verify component measurements and full TLS sessions"),
    "protocols": ("experiments.protocols", "Measure NoEnc and pairwise masking on identical integer inputs"),
    "fixed-updates": ("experiments.fixed_updates", "Compare equal successful updates with equal contact budgets"),
    "audit-fixed-updates": ("fedfe.analysis.fixed_updates", "Verify equal-update experiments and paired results"),
    "retry": ("experiments.drop_retry", "Compare attempt and commit budgets"),
    "recovery": ("experiments.bench", "Benchmark post-acceptance recovery over TLS"),
    "multiclient": ("experiments.multiclient", "Train across 5, 10 or 20 clients over TLS"),
    "audit-multiclient": ("fedfe.analysis.multiclient", "Check encrypted training and its reference"),
    "audit-directory": ("fedfe.analysis.directory", "Compare signed directory traffic over TLS"),
    "compute": ("experiments.compute", "Repeat matched batch and pipelined TLS admissions"),
    "audit-compute": ("fedfe.analysis.compute", "Recompute paired compute-stage statistics"),
    "dropout-grid": ("experiments.dropout_grid", "Measure post-freeze dropout across TLS training cohorts"),
    "audit-dropout-grid": ("fedfe.analysis.dropout_grid", "Audit recovery, threshold stops and paired costs"),
    "worker-grid": ("experiments.worker_grid", "Time verification pools on live TLS training batches"),
    "audit-worker-grid": ("fedfe.analysis.worker_grid", "Check worker timings and matched training inputs"),
    "scaling": ("experiments.scaling", "Measure server verification scaling"),
    "audit-scaling": ("fedfe.analysis.scaling", "Check the verification scaling measurements"),
    "fixtures": ("experiments.fixture", "Regenerate the first-round public vectors"),
    "audit": ("experiments.audit", "Check all published results in a temporary copy"),
    "verify": ("fedfe.analysis.verify", "Audit dynamic and fixed training"),
    "audit-verification": ("fedfe.analysis.verification", "Check paired proof timings and TLS outcomes"),
    "audit-baselines": ("fedfe.analysis.analysis_compare", "Recalculate paired baselines"),
    "audit-dropout": ("fedfe.analysis.dropaudit", "Audit preflight dropout"),
    "audit-retry": ("fedfe.analysis.retryaudit", "Audit retry trajectories"),
    "analyse": ("fedfe.analysis.analyse", "Check recovery results using the standard library"),
    "legacy": ("experiments.run", "Run WDBC and Digits studies"),
    "reproduce": ("experiments.reproduce", "Reproduce the legacy study"),
    "report": ("fedfe.analysis.report", "Build the legacy HTML report"),
    "compat": ("experiments.compat", "Install optional old script names locally"),
}


def main():
    parser = argparse.ArgumentParser(
        prog="python -m fedfe",
        description="FedFE experiment commands",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {cmd:18s} {desc}" for cmd, (_, desc) in COMMANDS.items()),
    )
    parser.add_argument("command", choices=COMMANDS, metavar="COMMAND")
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args(sys.argv[1:2])
    module = COMMANDS[args.command][0]
    sys.argv[:2] = [f"{parser.prog} {args.command}"]
    import_module(module).main()
