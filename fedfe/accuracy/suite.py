"""Reproduce named subsets. Subprocesses keep unrelated optional dependencies isolated."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .components import COMPONENTS
from .data import ALL, CORE


def jobs():
    head = "FedAvg FloatHead review"
    core = head + " FedProx FedRep FedAWA unchecked initial"
    common = "--seeds 101 102 103"
    extra = "Local FedPer FedBABU SCAFFOLD FedAdam FedNova Ditto FedALA FedPAC FedGH FedClassAvg Median TrimmedMean Krum Multi-Krum RFA fixed128"

    def batch(name, ds, methods, opts="", cases="clean", budget=50):
        return (
            name,
            [
                "--rounds",
                str(budget),
                "--datasets",
                *ds,
                "--methods",
                *methods.split(),
                "--cases",
                *cases.split(),
                *opts.split(),
            ],
        )

    return {
        "smoke": [
            batch(
                "quick",
                CORE[:3],
                "FedAvg FloatHead review unchecked",
                "--seeds 101",
                "clean overflow_1",
                3,
            )
        ],
        "core": [
            batch("main", CORE, core, common),
            batch(
                "main",
                CORE,
                "initial review unchecked",
                common,
                "overflow_1 overflow_2 within_flip label_shift",
            ),
        ],
        "methods": [
            batch("main", CORE[:3], extra, common),
            batch(
                "main",
                CORE[:3],
                "Median TrimmedMean Krum Multi-Krum RFA FedAvg FedAWA",
                common,
                "label_shift within_flip",
            ),
            batch("main", CORE[:3], "FedLWS ARC-Trim", common, "clean label_shift within_flip"),
        ],
        "wide": [batch("main", tuple(d for d in ALL if d not in CORE), head, common)],
        "scale": [
            batch("main", CORE[:1], head, "--seeds " + " ".join(map(str, range(101, n + 1))))
            for n in (110, 130)
        ]
        + [batch("main", CORE[:1], "FedAvg review", "--alpha 0 0.1 1.0")]
        + [batch(str(n), CORE[:1], "FedAvg review", budget=n) for n in (100, 200)],
        "test": [
            batch(
                "test",
                CORE[:3],
                "FloatHead FedAvg FedAWA FedLWS review unchecked",
                "--split test",
                "clean overflow_1",
            )
        ],
        "test-methods": [
            batch("test", CORE[:3], extra + " FedProx FedRep initial ARC-Trim", "--split test")
        ],
        "cnn": [
            batch(
                "cnn",
                CORE[:3],
                "FedAvg FedRep FedBN FloatHead review FedAWA",
                "--model cnn --batch 64 --eval-every 10",
            )
        ],
        "architecture": [
            batch(
                "vol",
                ("VesselMNIST3D",),
                "FedAvg review",
                "--model cnn3d --seeds 101 --batch 8",
                budget=3,
            ),
            batch(
                "deep",
                ("CIFAR-10",),
                "FedAvg review",
                "--model resnet18 --seeds 101 --batch 16",
                budget=3,
            ),
        ],
        "stress": [batch("main", CORE[:3], "initial review unchecked", common, "overflow_coarse")],
        "repeats": [
            batch(
                "main",
                CORE[:3],
                "FedAvg FloatHead initial review unchecked",
                "--seeds " + " ".join(map(str, range(101, n + 1))),
                "clean overflow_1",
            )
            for n in (110, 130)
        ],
        "faults": [
            batch("main", CORE[:1], "review pf-g1", common, "all"),
        ],
        "encrypted-test": [
            batch("test", CORE[1:3], "review pf-g1", "--split test", "clean overflow_1")
        ],
        "crypto": [
            batch("main", CORE[:1], "review pf-g1", common, "overflow_coarse"),
            batch("smoke", CORE[:3], "review pf-g1", "--seeds 101", budget=3),
            batch("smoke", CORE[:1], "pf-g1 review unchecked", "--seeds 101", "all", 3),
            batch("main", CORE[:1], "review pf-g1", common, "clean overflow_1"),
            batch("test", CORE[:1], "review pf-g1", "--split test", "clean overflow_1"),
        ],
        "components": [
            batch("smoke", CORE[:3], "review " + " ".join(COMPONENTS), "--seeds 101", budget=3)
        ],
    }


def main(tasks=None, default_root="runs/accuracy_v1"):
    tasks = jobs() if tasks is None else tasks
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", choices=tasks)
    p.add_argument("--root", type=Path, default=Path(default_root))
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--download", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    paths = []
    failed = []

    def call(parts):
        cmd = [sys.executable, "-m", "fedfe", "accuracy", *parts]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run and subprocess.run(cmd, env=os.environ.copy(), check=False).returncode:
            failed.append(cmd)

    for g in args.groups:
        for name, parts in tasks[g]:
            out = str(args.root / ("ac_" + name))
            call(
                ["run", "--out", out, "--device", args.device, *parts]
                + (["--download"] if args.download else [])
            )
            paths.append(out)
    for out in dict.fromkeys(paths):
        call(["report", "--out", out])
        call(["audit", "--out", out])
    if failed:
        raise SystemExit(
            f"{len(failed)} calls failed. Inspect jobs/*/errors.json and the preceding output."
        )


if __name__ == "__main__":
    main()
