"""Check both archived runs and their common public inputs using Python 3.12 only."""
from hashlib import sha256
import json
from pathlib import Path
import struct

from parallel import check_parallel as parallel
from serial import check_results as serial

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_manifest(directory):
    for record in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = record.split("  ", 1)
        path = directory / name
        if not path.resolve().is_relative_to(directory) or file_hash(path) != digest:
            raise ValueError(f"Unexpected file or digest mismatch: {path}")


def reference_sums():
    """Recompute each expected sum directly from the public five-client fixture."""
    result = {}
    for task, fx in json.loads((ROOT / "configs/fixtures.json").read_bytes()).items():
        weights = fx["w"]
        if len(weights) != 5 or len(fx["q"]) != 5:
            raise ValueError(f"Wrong client count: {task}")
        sums = [sum(w*x for w, x in zip(weights, column, strict=True))
                for column in zip(*fx["q"], strict=True)]
        raw = struct.pack(f'<{fx["dim"]}i', *sums)
        result[task] = dict(dim=fx["dim"], mass=sum(weights), sum_sha256=sha256(raw).hexdigest())
    return result


def main():
    previous = HERE / "serial/results"
    current = HERE / "parallel/results"
    for directory in (previous.parent, current.parent):
        verify_manifest(directory)
    meta = json.loads((current / "measures/metadata.json").read_bytes())
    serial_meta = json.loads((previous / "g1/first.json").read_bytes())
    if not (file_hash(ROOT / "configs/fixtures.json") ==
            meta["fixture_sha256"] == serial_meta["input_sha256"]):
        raise ValueError("Unexpected fixture version")
    proof = "fedfe/crypto/block_proof.py"
    if file_hash(ROOT / proof) != meta["file_sha256"][proof]:
        raise ValueError("Unexpected block proof version")
    expected = reference_sums()
    if expected != json.loads((parallel.REF / "first.json").read_bytes()):
        raise ValueError("Incorrect parallel reference sums")
    for row in serial.read(previous / "g1/first.csv"):
        if any(row[k] != str(v) for k, v in expected[row["dataset"]].items()):
            raise ValueError("Incorrect serial reference sum")

    _, metrics = serial.audit(previous)
    for name, keys in (("training", ("dataset", "step")), ("faults", ("dataset", "case")),
                       ("review", ("fixture", "attempt"))):
        parallel.equal_subset(parallel.read(parallel.REF / f"{name}.csv"),
                              serial.read(previous / "g1" / f"{name}.csv"), *keys)
    summary, _, _, seen = parallel.check_bench(current)
    summary.update(parallel.check_runs(current, seen))
    if summary != json.loads((current / "audit.json").read_bytes()):
        raise ValueError("Archived audit summary differs")
    print(f"PASS | {len(expected)} public tasks | {len(metrics)} medical training traces")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
