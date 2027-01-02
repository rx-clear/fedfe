"""Dispatch without importing training or crypto dependencies for offline analysis."""
import argparse
import sys
from importlib import import_module

COMMANDS = {
    "accuracy": ("fedfe.accuracy.runner", "Paired PF-G1 training, reporting and audit"),
    "client-trials": ("experiments.client_trials", "Compare client faults on MNIST, CIFAR-10 and MedMNIST"),
    "audit-client-trials": ("fedfe.analysis.client_trials", "Verify client trials and compare the six conditions"),
    "pf-checks": ("experiments.pf_checks", "Run PF-G1 release and recovery conformance checks"),
    "audit-pf-checks": ("fedfe.analysis.pf_checks", "Verify PF-G1 conformance records offline"),
    "pf-ablation": ("experiments.pf_ablation", "Compare three PF-G1 scale policies on paired medical runs"),
    "audit-pf-ablation": ("fedfe.analysis.pf_ablation", "Check PF-G1 ablations and summarize matched comparisons"),
    "pf-fedfe": ("experiments.pf_fedfe", "Test a pairing-free candidate with public updates only"),
    "audit-pf-fedfe": ("fedfe.analysis.pf_fedfe", "Recompute the pairing-free study and compare outputs"),
    "audit-paper": ("experiments.blocksys.audit", "Verify and optionally export BlockSys manuscript data"),
    "delivery": ("experiments.delivery", "Compare signed share directories and holder counts"),
    "audit-delivery": ("fedfe.analysis.delivery", "Verify the paired communication experiment"),
    "cohort": ("experiments.cohort", "Measure one complete aggregation at multiple client counts"),
    "cohort-inputs": ("experiments.cohort_inputs", "Recompute disjoint medical client inputs"),
    "audit-cohort": ("fedfe.analysis.cohort", "Verify roster selection, integer outputs and communication"),
    "dimension": ("experiments.dimension", "Benchmark proof layouts by model dimension"),
    "audit-dimension": ("fedfe.analysis.dimension", "Audit the dimension experiment and build its report"),
    "dimension-inputs": ("experiments.dim_inputs", "Recreate and check the public medical updates"),
    "cost": ("experiments.cost", "Time setup, registration, client proofs and protocol stages"),
    "audit-cost": ("fedfe.analysis.cost", "Verify and summarize the measured costs"),
    "review-crypto": ("experiments.review_crypto", "Verify post-check scale selection in secure sessions"),
    "review": ("experiments.review", "Compare provisional and post-check scale selection"),
    "audit-review": ("fedfe.analysis.review", "Audit scale selection and independent reference sums"),
    "malicious-crypto": ("experiments.malicious_crypto", "Run encrypted invalid-proof checks on MedMNIST"),
    "malicious": ("experiments.malicious", "Run paired MedMNIST client submission trials"),
    "audit-malicious": ("fedfe.analysis.malicious", "Check submission trials and optional encrypted records"),
    "replay-four": ("experiments.replay_four", "Recompute four-client sums at the logged scales"),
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
