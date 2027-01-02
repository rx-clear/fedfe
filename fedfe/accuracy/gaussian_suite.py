"""Replay Gaussian client-update experiments in a separate output tree."""

from .components import COMPONENTS
from .data import ALL, CORE
from .gaussian import COMBINED
from .suite import main

A = "clean gauss gauss_bound"
S = "gauss_fit gauss_low gauss_high gauss_add gauss_two"
HEAD = "review unchecked initial"
CORE_METHODS = HEAD + " FedAvg FloatHead"
OTHER = "FedProx FedRep FedPer FedBABU SCAFFOLD FedAdam FedNova Ditto FedALA FedPAC FedClassAvg Median TrimmedMean Krum Multi-Krum RFA FedAWA FedLWS ARC-Trim fixed128"


def jobs():
    ds = CORE[:3]

    def batch(name, methods, cases=A, opts="", data=ds, n=50):
        return name, [
            "--rounds",
            str(n),
            "--datasets",
            *data,
            "--methods",
            *methods.split(),
            "--cases",
            *cases.split(),
            *opts.split(),
        ]

    return {
        "smoke": [batch("smoke", "review pf-g1 unchecked", opts="--seeds 101", n=3)],
        "core": [batch("main", CORE_METHODS), batch("main", HEAD, S)],
        "methods": [batch("main", OTHER)],
        "test": [
            batch("test", CORE_METHODS + " " + OTHER, opts="--split test"),
            batch("test", HEAD, S, "--split test"),
        ],
        "encrypted-test": [batch("test", "review pf-g1", opts="--split test")],
        "crypto": [
            batch("main", "review", A + " " + S + " overflow_1", data=ds[:1]),
            batch("main", "pf-g1", A + " " + S + " " + " ".join(COMBINED), data=ds[:1]),
        ],
        "repeats": [
            batch("main", CORE_METHODS, opts="--seeds " + " ".join(map(str, range(101, n + 1))))
            for n in (110, 130)
        ],
        "wide": [
            batch(
                "main", "review unchecked FedAvg FloatHead", data=tuple(d for d in ALL if d not in ds)
            )
        ],
        "scale": [batch("main", "FedAvg review unchecked", opts="--alpha 0 0.1 1", data=ds[:1])]
        + [batch(str(n), "FedAvg review", data=ds[:1], n=n) for n in (100, 200)],
        "cnn": [
            batch(
                "cnn",
                "FedAvg FedRep FedBN FloatHead review FedAWA",
                "clean gauss",
                "--model cnn --batch 64 --eval-every 10",
            )
        ],
        "architecture": [
            batch(
                "vol",
                "FedAvg review",
                "clean gauss",
                "--model cnn3d --seeds 101 --batch 8",
                ("VesselMNIST3D",),
                3,
            ),
            batch(
                "deep",
                "FedAvg review",
                "clean gauss",
                "--model resnet18 --seeds 101 --batch 16",
                ("CIFAR-10",),
                3,
            ),
        ],
        "components": [
            batch(
                "smoke",
                "review " + " ".join(m for m in COMPONENTS if m not in ("RiseFL-L2", "FedFE-pairing")),
                "clean gauss_bound",
                "--seeds 101",
                ds,
                3,
            ),
            batch("smoke", "RiseFL-L2 FedFE-pairing", "clean gauss_bound", "--seeds 101", ds[:1], 3),
        ],
    }


if __name__ == "__main__":
    main(jobs(), "runs/gauss")
