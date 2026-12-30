"""Shared public experiment grid and deterministic serialization."""
import csv
from hashlib import sha256
from pathlib import Path

DATASETS = ("BreastMNIST", "PneumoniaMNIST", "VesselMNIST3D")
ARMS = ("fixed64", "dynamic", "review")
CASES = ("clean", "reject5")
SEEDS = range(101, 131)
ROUNDS = 50
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def fingerprint(array):
    return sha256(array.astype(">f8").tobytes()).hexdigest()


def save(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
