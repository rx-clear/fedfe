"""统一复现入口。每次新建 local_runs 下的独立目录。"""

from pathlib import Path
import argparse, subprocess, sys
from datetime import datetime
from fedfe.analysis.report import generate

from fedfe.paths import ROOT as HOME, RUNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["training", "proofs", "all"], default="training")
    args = parser.parse_args()
    out = RUNS / "local_runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)

    def call(*items):
        print("Running", *items, flush=True)
        subprocess.run([sys.executable, "-u", *items], cwd=HOME, check=True)

    def run(task, *options):
        call("run.py", task, *options, "--quantization", "legacy", "--out", str(out))

    if args.part in {"training", "all"}:
        call("-m", "unittest", "tests.test_training")
        run("compare", "--seeds", "extra")
        run("robust", "--seeds", "extra", "--attacks", "overflow")
    if args.part in {"proofs", "all"}:
        call("run.py", "check")
        run("blocks", "--dataset", "WDBC", "--widths", "16", "--repeat", "3")
        run("crypto", "--case", "fault")
    if args.part == "all":
        print(generate(out))
    print("Results", out)


if __name__ == "__main__":
    main()
