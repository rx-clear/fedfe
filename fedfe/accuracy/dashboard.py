"""Generate a self-contained offline viewer from already audited accuracy CSVs."""

import argparse
import csv
import json
from pathlib import Path

SOURCES = (
    "ac_test",
    "ac_main",
    "ac_cnn",
    "ac_100",
    "ac_200",
    "ac_deep",
    "ac_vol",
    "ac_smoke",
    "ac_quick",
)


def collect(root):
    content = {}
    for name in SOURCES:
        report = root / name / "report"
        if not (report / "summary.csv").is_file():
            continue
        content[name] = {}
        for key in ("summary", "per_seed", "paired", "agreement"):
            with (report / (key + ".csv")).open(encoding="utf-8", newline="") as stream:
                rows = []
                for row in csv.DictReader(stream):
                    rows.append(
                        {k: v for k, v in row.items() if v and k not in {"signature", "model_digest"}}
                    )
                content[name][key] = rows
    if not content:
        raise ValueError("No reports. Run the experiment suite and audit first.")
    return content


def write(root, output):
    records = collect(root)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    data = json.dumps(records, separators=(",", ":")).replace("<", r"\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("/*DATA*/", data), encoding="utf-8")
    print(output, len(records), "reports")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/accuracy_v1"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    write(args.root, args.output or args.root / "PF-G1-results.html")


if __name__ == "__main__":
    main()
