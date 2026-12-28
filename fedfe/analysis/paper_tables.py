"""Export plaintext training summaries with paper labels, preserving archived method IDs."""
import argparse
from pathlib import Path

from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.paths import RESULTS

STUDIES = ("dynamic", "baselines", "dropout", "convergence")
FEDFE_LABEL = "FedFE (Ours)"


def method_label(method):
    """Only the five-client dynamic policy is the main FedFE training variant."""
    return FEDFE_LABEL if method in ("Dynamic5", "dynamic5") else method


def export(root, out):
    tables = {}
    for study in STUDIES:
        rows = read_csv(root / study / "summary.csv")
        for row in rows:
            row["method"] = method_label(row["method"])
        tables[study] = rows
    out.mkdir(parents=True, exist_ok=False)
    for study, rows in tables.items():
        write_csv(out / f"{study}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS, help="Parent of the four study folders")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the four tables")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    export(args.root, args.out)
