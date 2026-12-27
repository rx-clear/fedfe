"""Design and offline audit for the range-proof verification benchmark."""
import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import median

from fedfe.paths import CONFIGS, RESULTS

FIXTURES = CONFIGS / "fixtures.json"


def scenarios(workers, clients, dimensions, grid=False):
    """The first entry of each axis defines the common operating point."""
    axes = workers, clients, dimensions
    if any(not axis or len(set(axis)) != len(axis) or
           any(type(n) is not int or n < 1 for n in axis) for axis in axes):
        raise ValueError("Axes must be nonempty lists of distinct positive integers")
    if max(workers) > 5:
        raise ValueError("Use 1 to 5 verification workers")
    if grid:
        return list(product(*axes))
    w, n, d = (axis[0] for axis in axes)
    return ([(i, n, d) for i in workers] + [(w, i, d) for i in clients[1:]] +
            [(w, n, i) for i in dimensions[1:]])


def workload(cases, repeats):
    """Count the distinct inputs generated and timed checks, excluding warmup."""
    sizes_by_dimension = {}
    for _, n, d in cases:
        sizes_by_dimension[d] = max(sizes_by_dimension.get(d, 0), n)
    return dict(scenarios=len(cases), trials=len(cases) * repeats,
                inputs=sum(sizes_by_dimension.values()),
                proof_checks=sum(n for _, n, _ in cases) * repeats,
                coordinate_checks=sum(n * d for _, n, d in cases) * repeats)


def schedule(cases, repeats, seed):
    """Randomize once, then move each case through different timing positions."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Use at least one repeat")
    order = list(cases)
    random.Random(seed).shuffle(order)
    rotations = min(repeats, len(cases))
    for r in range(repeats):
        offset = (r % rotations) * len(cases) // rotations
        for case in order[offset:] + order[:offset]:
            yield r + 1, case


def fixture(dataset, dimensions):
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    if dataset not in data or max(dimensions) > data[dataset]["dim"]:
        raise ValueError("Choose a published dataset and dimensions within its update length")
    return data[dataset]["q"]


def batch_id(digests):
    return hashlib.sha256(b"".join(bytes.fromhex(d) for d in digests)).hexdigest()


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sizes(dim):
    """Wire lengths of a ciphertext and a joint proof with 32-coordinate blocks."""
    return 48 * dim, 928 * dim + 96 * ((dim + 31) // 32)


def check_inputs(rows, cases, vector_count):
    expected = {(d, i) for _, n, d in cases for i in range(1, n + 1)}
    hashes = {}
    for row in rows:
        d, i = int(row["dimension"]), int(row["client"])
        if (d, i) not in expected or (d, i) in hashes:
            raise ValueError("Unexpected or duplicate proof input")
        if int(row["fixture_row"]) != (i - 1) % vector_count + 1:
            raise ValueError("Different public input selection")
        if (int(row["ciphertext_B"]), int(row["proof_B"])) != sizes(d):
            raise ValueError("Unexpected submission length")
        digest = row["sha256"]
        if len(digest) != 64 or bytes.fromhex(digest).hex() != digest:
            raise ValueError("Invalid submission fingerprint")
        hashes[d, i] = digest
    if hashes.keys() != expected or len(set(hashes.values())) != len(expected):
        raise ValueError("Missing or repeated submission")
    return {(n, d): batch_id(hashes[d, i] for i in range(1, n + 1))
            for n, d in {(n, d) for _, n, d in cases}}


def summarize(samples):
    rows = []
    for (w, n, d), times in sorted(samples.items(), key=lambda item: (*item[0][1:], item[0][0])):
        baseline = samples.get((1, n, d))
        ms = median(times)
        ct, proof = sizes(d)
        rows.append(dict(
            workers=w, clients=n, dimension=d, repeats=len(times),
            median_ms=round(ms, 6), min_ms=min(times), max_ms=max(times),
            clients_per_s=round(1000 * n / ms, 4), coordinates_per_s=round(1000 * n * d / ms, 4),
            speedup_vs_serial=round(median(baseline) / ms, 4) if baseline else "",
            ciphertext_B=n * ct, proof_B=n * proof, payload_B=n * (ct + proof),
        ))
    return rows


def compute(folder):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if (cfg["mode"], cfg["width"], cfg["limit"], cfg["warmup_dimensions"]) != ("joint", 32, 31, 1):
        raise ValueError("Unrecognized verification settings")
    if cfg["fixture_sha256"] != hashlib.sha256(FIXTURES.read_bytes()).hexdigest():
        raise ValueError("Different public fixture file")
    cases = scenarios(cfg["workers"], cfg["clients"], cfg["dimensions"], cfg["grid"])
    vectors = fixture(cfg["dataset"], cfg["dimensions"])
    inputs = read_csv(folder / "inputs.csv")
    batches = check_inputs(inputs, cases, len(vectors))
    samples, report = check_trials(folder, cfg, cases, batches, len(inputs))
    return summarize(samples), report


def check_trials(folder, cfg, cases, batches, input_count):
    """Check every scheduled execution against its own expected batch digest."""
    records = read_csv(folder / "raw.csv")
    plan = schedule(cases, cfg["repeat"], cfg["order_seed"])
    if len(records) != len(cases) * cfg["repeat"]:
        raise ValueError("Incomplete measurement grid")
    samples = defaultdict(list)
    for position, (row, (trial, case)) in enumerate(zip(records, plan, strict=True), 1):
        keys = ("order", "trial", "workers", "clients", "dimension")
        if tuple(int(row[k]) for k in keys) != (position, trial, *case):
            raise ValueError(f"Unexpected measurement at position {position}")
        _, n, d = case
        if int(row["checked"]) != n or int(row["accepted"]) != n:
            raise ValueError("Incomplete verification")
        if row["batch_sha256"] != batches[n, d]:
            raise ValueError("Different proof batch in paired measurements")
        ct, proof = sizes(d)
        if int(row["ciphertext_B"]) != ct * n or int(row["proof_B"]) != proof * n:
            raise ValueError("Incorrect batch length")
        elapsed = float(row["elapsed_ms"])
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid elapsed time")
        samples[case].append(elapsed)
    report = dict(status="PASS", scenarios=len(cases), trials=len(records), inputs=input_count,
                  proof_checks=sum(n * len(t) for (_, n, _), t in samples.items()),
                  coordinate_checks=sum(n * d * len(t) for (_, n, d), t in samples.items()),
                  raw_sha256=hashlib.sha256((folder / "raw.csv").read_bytes()).hexdigest())
    return samples, report


def finalize(folder):
    rows, report = compute(folder)
    write_csv(folder / "summary.csv", rows)
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


def audit(folder):
    rows, report = compute(folder)
    expected = [{k: str(v) for k, v in row.items()} for row in rows]
    if read_csv(folder / "summary.csv") != expected:
        raise ValueError("Summary differs from the measured trials")
    if json.loads((folder / "audit.json").read_text(encoding="utf-8")) != report:
        raise ValueError("Archived scaling audit differs from the measurements")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=RESULTS / "scaling")
    parser.add_argument("--plot", type=Path, help="Optional new .svg file for the three anchor slices")
    args = parser.parse_args()
    report = audit(args.directory)
    if args.plot:
        from fedfe.analysis.scaling_plot import draw

        cfg = json.loads((args.directory / "config.json").read_text(encoding="utf-8"))
        draw(cfg, read_csv(args.directory / "summary.csv"), args.plot)
    print(json.dumps(report, indent=2))
