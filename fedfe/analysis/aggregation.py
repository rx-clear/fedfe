"""Check matched aggregation trials, separate modeled costs and authenticated TLS sessions."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil, isfinite, isqrt
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory

from experiments.protocols import FIXTURES, digest, fixtures, prepare
from fedfe.analysis.aggregation_plot import render
from fedfe.analysis.analyse import check, collect, percentile
from fedfe.analysis.convergence import DATASETS
from fedfe.analysis.scaling import read_csv, sizes, write_csv
from fedfe.crypto.sum_bench import MODES
from fedfe.paths import RESULTS

ARCHIVE = RESULTS / "aggregation"
SCALES = (512, 512, 512, 256, 128, 64)
RATES = (20, 40)


def reference(dataset, rate):
    """Load just seed 101 and the final endpoint of the 50-update study."""
    folder = RESULTS / "fixed_updates" / str(rate) / dataset
    trace = [r for r in read_csv(folder / "rounds.csv") if r["seed"] == "101"]
    endpoint, = [r for r in read_csv(folder / "endpoints.csv") if r["seed"] == "101"
                 and r["method"] == "Dynamic5" and r["endpoint"] == "updates"]
    masks = {}
    for i, record in enumerate(trace, 1):
        mask, profile = record["online"], int(record["profile"])
        check(len(mask) == 5 and set(mask) <= set("01") and int(record["attempt"]) == i, "Invalid trace")
        if mask.count("1") >= 4:
            check(1 <= profile <= len(SCALES), "Invalid profile")
            masks[len(masks)+1] = (mask, SCALES[profile-1])
        else:
            check(profile == 0, "Commit without quorum")
        check(int(record["commits"]) == len(masks), "Bad commit count")
    check(len(masks) == int(endpoint["commits"]) == 50 and len(trace) == int(endpoint["attempts"]),
          "Unexpected contact budget")
    matrix = list(map(int, endpoint["assigned"].split()))
    k, n = isqrt(len(matrix)), sum(matrix)
    common = list(map(int, endpoint["common_correct"].split()))
    check(k*k == len(matrix) and n > 0 and min(matrix) >= 0 and len(common) == 5
          and all(0 <= v <= n for v in common), "Invalid scores")
    return masks, dict(dataset=dataset, seed=101, drop_pct=rate, attempts=len(trace), updates=50,
                       participants=sum(mask.count("1") for mask, _ in masks.values()),
                       assigned_pct=round(100*sum(matrix[::k+1])/n, 6),
                       common_pct=round(100*sum(common)/(5*n), 6))


def model(n, m, weight):
    """Paper Table II total column, with integer block rounding and local packing widths."""
    width = 2047 // (62 * weight).bit_length()
    blocks = ceil(m / width)
    ct, proof = sizes(m)
    return dict(BatchCrypt=2048*n*(2*blocks+1), HybridAlpha=256*(4*n+2*m*n+1),
                Masking=n*(20*m+2748*(n-1)+512), CryptoFE=n*(6144*m+31672),
                Lepcat=n*(4096*blocks+2748*n+25340), NoEnc=32*n*m,
                FedFE=8*n*(ct+proof))


def check_trial(row, ds, mask, scale, fx, pos, mode):
    count, dim = mask.count("1"), fx["dim"]
    weight = sum(w for bit, w in zip(mask, fx["w"], strict=True) if bit == "1")
    check(row["dataset"] == ds and row["online"] == mask and int(row["scale"]) == scale
          and int(row["weight"]) == weight and int(row["dim"]) == dim, "Mismatched training input")
    check(int(row["position"]) == pos and row["mode"] == mode, "Order or mode changed")
    expected = "encoded" if mode == "HybridAlpha-encoded" else "integer"
    check(row["verified_as"] == expected and int(row["verified_coordinates"]) == dim, "Output scope")
    if mode in ("NoEnc", "Masking"):
        per_client = 4*dim
    elif mode == "HybridAlpha-encoded":
        per_client = 96*dim
    else:
        per_client = 512*ceil(dim / (2047 // (62*weight).bit_length()))
    check(int(row["vector_B"]) == count*per_client and int(row["ns"]) > 0, "Length or time")
    fingerprint = row["reference_sha256"]
    check(len(fingerprint) == 64 and bytes.fromhex(fingerprint).hex() == fingerprint, "Invalid digest")


def component_table(ds, pct, dim, groups):
    rows = []
    for mode in (*MODES, "CryptoFE"):
        trials = groups.get(mode, [])
        times = [int(r["ns"])/1e6 for r in trials]
        scope = trials[0]["verified_as"] if trials else "not_reproduced"
        rows.append(dict(dataset=ds, drop_pct=pct, dim=dim, mode=mode, verified_as=scope,
                         trials=len(trials), median_ms=round(median(times), 6) if trials else "",
                         p95_ms=round(percentile(times, .95), 6) if len(times) > 1 else "",
                         total_ms=round(sum(times), 6) if trials else "",
                         vector_B=sum(int(r["vector_B"]) for r in trials) if trials else ""))
    return rows


def regenerate(job):
    from experiments.aggregation_study import capture

    ds, pct = job
    saved = {}
    for i, batch in enumerate(capture(ds, pct), 1):
        rows = prepare(batch["vectors"], batch["weights"])
        saved[i] = digest(tuple(map(sum, zip(*rows, strict=True))))
    return job, saved


def check_cores(root, replay=False):
    folder = root / "cores"
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    check(config["rates"] == list(RATES) and config["seed"] == 101 and config["updates"] == 50
          and config["bits"] == 2048 and config["workers"] >= 1 and config["setup_ns"] > 0
          and config["warmup_per_worker"] == config["fixture_round"] == 1
          and config["fixture_sha256"] == sha256(FIXTURES.read_bytes()).hexdigest(), "Core config")
    regenerated = {}
    if replay:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=3) as pool:
            regenerated = dict(pool.map(regenerate, [(ds, pct) for ds in DATASETS for pct in RATES]))
    public = fixtures()
    summary, accuracy, communication, pooled = [], [], [], defaultdict(lambda: defaultdict(list))
    for ds in DATASETS:
        fx = public[ds]
        dim = fx["dim"]
        grid = defaultdict(list)
        for r in read_csv(folder / f"{ds}.csv"):
            grid[int(r["drop_pct"]), int(r["update"])].append(r)
        for pct in (0, *RATES):
            if pct:
                masks, score = reference(ds, pct)
                accuracy.append(score)
                saved = regenerated[ds, pct] if replay else {}
            else:
                masks = {1: ("11111", fx["scale"])}
                saved = {1: digest(tuple(map(sum, zip(*prepare(fx["q"], fx["w"]), strict=True))))}
            groups, estimates = defaultdict(list), defaultdict(int)
            for i, (mask, scale) in masks.items():
                batch = grid.pop((pct, i), [])
                order = list(MODES)
                Random(f"101/{ds}/{pct}/{i}").shuffle(order)
                check(len(batch) == len(order), "Incomplete or duplicated batch")
                fingerprint = saved.get(i, batch[0]["reference_sha256"])
                for pos, (r, mode) in enumerate(zip(batch, order, strict=True), 1):
                    check_trial(r, ds, mask, scale, fx, pos, mode)
                    check(r["reference_sha256"] == fingerprint, "Different expected sum")
                    groups[mode].append(r)
                    if pct:
                        pooled[dim][mode].append(r)
                for name, bits in model(mask.count("1"), dim, int(batch[0]["weight"])).items():
                    estimates[name] += bits
            summary.extend(component_table(ds, pct, dim, groups))
            for mode, bits in estimates.items():
                scope = {"NoEnc": "int32_vectors", "FedFE": "ciphertexts_and_proofs"}.get(
                    mode, "Qian_table_II_total")
                communication.append(dict(dataset=ds, drop_pct=pct, updates=len(masks), mode=mode,
                                          model_scope=scope, estimated_bits=bits))
        check(not grid, "Unknown update")
    pooled_rows = [r for dim in sorted(pooled) for r in component_table("pooled", "20+40", dim, pooled[dim])]
    return {"summary.csv": summary, "pooled.csv": pooled_rows, "accuracy.csv": accuracy,
            "communication_model.csv": communication}


def check_fedfe(folder):
    cfg, rows = collect(folder)
    check(cfg["full"] is True and cfg["cases"] == ["all5"] and cfg["cases_definition"]["all5"] == [5, 0, 0, 0]
          and cfg["verify_workers"] == 5 and cfg["warmup"] == 0 and cfg["repeat"] == 1
          and len(rows) == len(DATASETS) and set(cfg["datasets"]) == set(DATASETS), "FedFE TLS design")
    keys = ("dataset", "dim", "accepted_weight", "session_ms", "measured_phases_tls_B", "handshake_tls_B",
            "ct_per_client_B", "proof_per_client_B", "coordinates_checked", "max_abs_error")
    for r in rows:
        check(isfinite(r["session_ms"]) and r["session_ms"] > 0, "Session time")
    return [{k: r[k] for k in keys} for r in sorted(rows, key=lambda r: DATASETS.index(r["dataset"]))]


def audit(root=ARCHIVE, *, export=False, replay=False):
    """Rebuild tables without the training stack unless an independent replay is requested."""
    tables = check_cores(root, replay)
    tables["tls.csv"] = check_fedfe(root / "fedfe")
    rows = tables["summary.csv"]
    inputs = [p for subdir in ("cores", "fedfe") for p in sorted((root / subdir).iterdir()) if p.is_file()]
    report = dict(status="PASS", successful_updates=sum(r["updates"] for r in tables["accuracy.csv"]),
                  fixture_batches=len(DATASETS), component_trials=sum(r["trials"] for r in rows),
                  integer_coordinates=sum(r["trials"]*r["dim"] for r in rows if r["verified_as"] == "integer"),
                  encoded_coordinates=sum(r["trials"]*r["dim"] for r in rows if r["verified_as"] == "encoded"),
                  tls_sessions=len(tables["tls.csv"]),
                  tls_coordinates=sum(r["coordinates_checked"] for r in tables["tls.csv"]),
                  sha256={p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in inputs})
    with TemporaryDirectory() as tmp:
        dest = Path(tmp)
        for filename, records in tables.items():
            write_csv(dest / filename, records)
        (dest / "timing.svg").write_text(render(tables["pooled.csv"]), encoding="utf-8")
        (dest / "audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        for p in dest.iterdir():
            target = root / p.name
            if export:
                check(root.resolve() != ARCHIVE.resolve(), "Export into a fresh experiment directory")
                target.write_bytes(p.read_bytes())
            else:
                check(target.read_bytes() == p.read_bytes(), f"Published {p.name} changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--export", action="store_true", help="Write reports in a new experiment root")
    parser.add_argument("--replay", action="store_true", help="Regenerate all 600 sums from the training data")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, export=args.export, replay=args.replay), indent=2))
