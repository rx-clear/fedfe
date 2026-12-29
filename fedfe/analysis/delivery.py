"""Audit paired share distribution runs using independent arithmetic and serialization."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import msgpack

from experiments.delivery import MODES, files, grid, name
from experiments.cohort_inputs import INPUTS
from fedfe.analysis.cohort import check_record, read, require, validate_config, verify_inputs
from fedfe.analysis.cost import FRAMES, frame_reference
from fedfe.core.output_data import save
from fedfe.paths import RESULTS, RUNS
from fedfe.analysis.paper_versions import DELIVERY

METRICS = ("selected_B", "deposit_B", "sharing_s", "recover_s", "online_s", "share_packets")


def depth(i, size):
    """Iteratively pair adjacent leaves and promote an odd last node, without padding."""
    require(0 <= i < size, "Invalid leaf position")
    steps = 0
    while size > 1:
        steps += int((i ^ 1) < size)
        i //= 2
        size = (size + 1) // 2
    return steps


def pack(value):
    return msgpack.packb(value, use_bin_type=True)


def frame(value):
    return 4 + len(pack(value))


def sizes(mode, case, trial, roster, weights, attempt):
    """Independent reference encoder. Does not import the protocol or the cost meter."""
    require(mode in MODES[1:], "Wrong delivery variant")
    n = len(roster)
    compact = mode in ("both", "tree")
    holders = list(roster)
    if mode != "tree":
        prefix = ["FedFE-rotation-v1", [case["dataset"], case["seed"], trial], 1, attempt, roster]
        ordering = sorted((sha256(pack(prefix + [i])).digest(), i) for i in roster)
        holders = sorted(i for _, i in ordering[:5])
    base = frame_reference(tuple(weights)).copy()
    directory = []
    packets = {i: [] for i in roster}
    up = paths = 0
    for i in roster:
        others = [j for j in holders if j != i]
        manifest = bytes(32) if compact else [[j, bytes(32)] for j in others]
        entry = [[bytes(48)] * 2, [bytes(48)] * 3, manifest, bytes(64)]
        directory.append(entry)
        up += frame([entry, [[j, bytes(188)] for j in others]])
        for position, j in enumerate(others):
            item = [i, bytes(188)]
            if compact:
                count = depth(position, len(others))
                paths += count * 32
                item.append([bytes(32)] * count)
            packets[j].append(item)
    down = sum(frame([directory, bytes(64), incoming]) for incoming in packets.values())
    count = sum(map(len, packets.values()))
    require(count == len(holders) * (n - 1), "Inconsistent route count")
    base.update(
        deposit_up_B=up,
        deposit_down_B=down,
        holders=holders,
        packet_count=count,
        paths_B=paths,
        hash_down_B=32 * n * (n if compact else count),
    )
    return base


def record(raw, case, trial, mode, seen):
    require(raw["mode"] == mode, "Wrong experimental condition")
    layout = None
    if mode != "original":

        def layout(roster, weights, attempt):
            return sizes(mode, case, trial, roster, weights, attempt)

    else:
        keys = {"holders", "packet_count", "paths_B", "hash_down_B"}
        require(not any(keys.intersection(a) for a in raw["attempts"]), "Unexpected routing fields")
    row = check_record(raw, case, trial, seen, layout=layout)
    final = raw["attempts"][-1]
    holders = final.get("holders", final["participants"])
    row.setdefault("paths_B", 0)
    row.update(
        mode=mode,
        deposit_B=row["deposit_up_B"] + row["deposit_down_B"],
        holders=len(holders),
        spare=row["responses"] - row["threshold"],
        holder_ids=" ".join(map(str, holders)),
        responder_ids=" ".join(map(str, final["responses"])),
        input_digest=raw["input_digest"],
    )
    return row


def check_saved(root, cfg, partial=False, previous=None):
    current = files()
    historical = not partial and cfg["hashes"] == DELIVERY
    require((cfg["hashes"] == current or historical) and
            cfg["controls"] in ("all", "none", "first"), "Profile mismatch")
    if historical:
        require(current["configs/cohort_inputs.json"] == DELIVERY["configs/cohort_inputs.json"],
                "Archived cohort input mismatch")
    current.pop("fedfe/crypto/distribution.py")
    validate_config(dict(cfg, hashes=current))
    source = verify_inputs()
    if not partial:
        require((root / "FINISHED.txt").read_text().strip() == "complete", "Incomplete execution")
    if previous:
        validate_config(read(previous / "config.json"))
        require((previous / "FINISHED.txt").read_text().strip() == "complete", "Incomplete prior run")
    pending = set((root / "samples").glob("*.json"))
    seen, rows, coords, comparisons = set(), [], [], {}
    matched = 0
    for job in grid(cfg):
        ds, n, trial, mode = job
        path = root / "samples" / name(job)
        if partial and path not in pending:
            continue
        require(path in pending, "Missing sample " + path.name)
        pending.remove(path)
        raw = read(path)
        case = source[ds, n]
        row = record(raw, case, trial, mode, seen)
        same = [raw[k] for k in ("weight_sum", "effective_weights", "decrypted", "input_digest")]
        same += [row[k] for k in ("upload_up_B", "vote_up_B", "vote_down_B", "final_scale")]
        require(comparisons.setdefault(job[:3], same) == same, "Different inputs, uploads or outputs")
        if mode == "original" and previous:
            old = read(previous / "samples" / f"{ds}_{n:02}_001.json")
            prior = check_record(old, case, 1, set())
            require(
                old["decrypted"] == raw["decrypted"] and all(row[k] == prior[k] for k in FRAMES),
                "Baseline differs from the archived output or frame lengths",
            )
            matched += 1
        rows.append(row)
        for i, (v, z) in enumerate(zip(raw["reference"], raw["decrypted"], strict=True), 1):
            coords.append(
                dict(
                    dataset=ds,
                    n=n,
                    trial=trial,
                    mode=mode,
                    coordinate=i,
                    reference=v,
                    decrypted=z,
                    difference=z - v,
                )
            )
    require(not pending, "Unexpected sample files")
    return rows, coords, matched


def compare(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["dataset"], row["n"], row["trial"]][row["mode"]] = row
    pairs = []
    for (ds, n, trial), arms in sorted(groups.items()):
        base = arms["original"]
        for mode in MODES[1:]:
            if mode not in arms:
                continue
            row = arms[mode]
            d = dict(
                dataset=ds,
                n=n,
                trial=trial,
                mode=mode,
                accepted=row["accepted"],
                responses=row["responses"],
                spare=row["spare"],
                paths_B=row["paths_B"],
            )
            for k in METRICS:
                d["original_" + k] = base[k]
                d[k] = row[k]
                d["saving_pct_" + k] = 100 * (base[k] - row[k]) / base[k]
            pairs.append(d)
    return pairs


def summarize(pairs):
    result = []
    for n in sorted({p["n"] for p in pairs}):
        for mode in ("both", "tree", "holders"):
            items = [p for p in pairs if p["n"] == n and p["mode"] == mode]
            if not items:
                continue
            out = dict(
                n=n,
                mode=mode,
                pairs=len(items),
                min_responses=min(p["responses"] for p in items),
                max_responses=max(p["responses"] for p in items),
                paths_B=median(p["paths_B"] for p in items),
            )
            for k in METRICS:
                for key in ("original_" + k, k, "saving_pct_" + k):
                    vals = [p[key] for p in items]
                    out[key] = median(vals)
                    out["min_" + key] = min(vals)
                    out["max_" + key] = max(vals)
            result.append(out)
    return result


def audit(root, out, previous=None, replay=False, figure=False):
    cfg = read(root / "config.json")
    if replay:
        from experiments.cohort_inputs import regenerate

        require(regenerate() == read(INPUTS), "Training input mismatch")
        print("PASS all 15 input partitions rebuilt from images")
    rows, coords, matched = check_saved(root, cfg, previous=previous)
    pairs = compare(rows)
    summary = summarize(pairs)
    meta = dict(
        status="PASS",
        sessions=len(rows),
        main_pairs=sum(p["mode"] == "both" for p in pairs),
        previous_matches=matched,
        checked=sum(r["n"] + (r["attempts"] - 1) * (r["n"] - 1) for r in rows),
        excluded=len(rows),
        accepted=sum(r["accepted"] for r in rows),
        verified_key_rows=2 * len(rows),
        matched_coordinates=len(coords),
        max_integer_error=max(abs(r["difference"]) for r in coords),
        retries=sum(r["attempts"] - 1 for r in rows),
    )
    out.mkdir(exist_ok=True, parents=True)
    for stem, records in [
        ("sessions", rows),
        ("coordinates", coords),
        ("paired", pairs),
        ("summary", summary),
    ]:
        save(out, stem + ".csv", records)
    from fedfe.analysis.delivery_report import render

    (out / "report.html").write_text(render(cfg, meta, summary, rows), encoding="utf8")
    if figure:
        from fedfe.analysis.delivery_plot import plot

        plot(out, summary)
    (out / "audit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print(meta)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path, nargs="?", default=RUNS / "delivery")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--previous", type=Path, help="Compare against the original cohort archive")
    ap.add_argument("--replay", action="store_true", help="Recompute the public training inputs")
    ap.add_argument("--figure", action="store_true", help="Write vector and raster charts")
    a = ap.parse_args()
    out = a.out or a.run / "summary"
    if out.resolve().is_relative_to(RESULTS.resolve()):
        ap.error("Choose an output directory outside results/ with --out")
    if out.resolve() in (a.run.resolve(), (a.run / "samples").resolve()):
        ap.error("Keep summaries separate from samples")
    audit(a.run, out, a.previous, a.replay, a.figure)


if __name__ == "__main__":
    main()
