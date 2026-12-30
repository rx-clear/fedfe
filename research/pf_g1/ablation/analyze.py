"""Validate the archived experiment and regenerate the derived CSVs. Standard library only."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import product
from math import sqrt, isfinite
from pathlib import Path
from statistics import mean, median, stdev
import argparse

from common import DATASETS, SEEDS, CASES, ARMS, ROUNDS, ROOT, HERE, save, read, require

# Two-sided 95% Student t critical value for the 30 paired seeds.
T29 = 2.045229642132703
SCALES = (64, 128, 256, 512)


def payload(n):
    # 16-coordinate PF-G1: one 48-byte point per coordinate,
    # one joint block per submitter and one sealed packet per directed peer.
    return n*16*48, n*(16*928+96), n*(n-1)*92


def unique(rows, *fields):
    by = {tuple(r[f] for f in fields): r for r in rows}
    require(len(by) == len(rows), f"duplicate {fields}")
    return by


def check_training(root):
    by = unique(read(root/"training.csv"), "dataset", "seed", "case", "arm")
    require(set(by) == set(product(DATASETS, map(str, SEEDS), CASES, ARMS)), "training grid")
    events = read(root/"retries.csv")
    unique(events, "dataset", "seed", "step")
    count = Counter()
    for e in events:
        ds, seed = e["dataset"], e["seed"]
        require((ds, seed, "reject5", "review") in by and e["case"] == "reject5"
                and 2 <= int(e["step"]) <= ROUNDS, "invalid retry event")
        a, b = int(e["initial"]), int(e["final"])
        require(a in SCALES and b in SCALES and a < b, "scale did not improve")
        require(0 <= float(e["mae_after"]) <= float(e["mae_before"])+1e-15, "retry MAE")
        for field, s in (("before", a), ("after", b)):
            for name in ("mae_", "aggregate_"):
                require(0 <= float(e[name+field]) <= .5/s+1e-15, "quantization bound")
        count[ds, seed] += 1
    for (ds, seed, case, arm), row in by.items():
        require(int(row["rounds"]) == sum(int(row[f"s{s}"]) for s in SCALES) == ROUNDS,
                "training length")
        require(all(int(row[f"s{s}"]) >= 0 for s in SCALES), "invalid scale count")
        if arm == "fixed64":
            require(int(row["s64"]) == ROUNDS, "fixed scale")
        expected = count[ds, seed] if case == "reject5" and arm == "review" else 0
        require(int(row["retries"]) == expected, "retry count")
        reference = by[ds, seed, case, "dynamic"]
        require(row["start"] == by[ds, seed, "clean", "dynamic"]["start"]
                and row["n_val"] == reference["n_val"] and int(row["n_val"]) > 0, "matching")
        for field in ("accuracy", "macro_f1", "mae", "aggregate_mae"):
            require(0 <= float(row[field]) <= (1 if field in ("accuracy","macro_f1") else .5/64),
                    "invalid score")
        if arm == "review" and not expected:
            require(all(row[k] == v for k, v in reference.items() if k != "arm"), "no-retry drift")
    # Match the earlier four-site evaluation, not the clean five-site scores.
    for ds in DATASETS:
        source = ROOT/"results/blocksys/review"/ds/"runs.csv"
        with source.open(encoding="utf-8-sig", newline="") as f:
            archive = unique(list(csv.DictReader(f)), "seed", "case")
        for seed, (label, arm) in product(map(str, SEEDS), [("reviewed", "review"), ("original", "dynamic")]):
            prev = archive[seed, label]
            now = by[ds, seed, "reject5", arm]
            require(all(abs(float(now[k])*100-float(prev[k+"_4_pct"])) < 1e-10
                        for k in ("accuracy", "macro_f1")), "previous run mismatch")
    return by, events


def summarize(by, events):
    totals, paired, changes = [], [], []
    for ds, case in product(DATASETS, CASES):
        groups = {arm: [by[ds, str(seed), case, arm] for seed in SEEDS] for arm in ARMS}
        for arm, rows in groups.items():
            repeats = sum(int(r["retries"]) for r in rows)
            stats = {k: mean(float(r[k]) for r in rows) for k in ("accuracy","macro_f1","mae","aggregate_mae")}
            total = len(rows)*ROUNDS
            totals.append(dict(dataset=ds, case=case, arm=arm, seeds=len(rows), rounds=total,
                               retries=repeats, extra_uploads=4*repeats, **stats,
                               estimated_payload_B=total*sum(payload(5))+repeats*sum(payload(4))))
        for arm, base in (("dynamic", "fixed64"), ("review", "dynamic")):
            for field in ("accuracy", "macro_f1"):
                diffs = [100*(float(a[field])-float(b[field]))
                         for a,b in zip(groups[arm], groups[base], strict=True)]
                avg = mean(diffs)
                margin = T29 * stdev(diffs)/sqrt(len(diffs))
                paired.append(dict(dataset=ds, case=case, arm=arm, baseline=base, metric=field,
                                   mean_pp=avg, low_pp=avg-margin, high_pp=avg+margin,
                                   wins=sum(d>0 for d in diffs), ties=diffs.count(0),
                                   losses=sum(d<0 for d in diffs)))
    for ds in (*DATASETS, "pooled"):
        subset = [r for r in events if ds in ("pooled", r["dataset"])]
        eligible = len(SEEDS)*(ROUNDS-1)*(len(DATASETS) if ds == "pooled" else 1)
        for metric in ("mae","aggregate"):
            row = dict(dataset=ds, metric=metric, eligible=eligible, retries=len(subset),
                       seeds_with_retry=len({(r["dataset"],r["seed"]) for r in subset}))
            before, after = [[float(r[metric+"_"+k]) for r in subset] for k in ("before","after")]
            row.update(before=mean(before) if before else "", after=mean(after) if after else "",
                       reduction_pct=100*(1-mean(after)/mean(before)) if before and sum(before) else "",
                       worse=sum(y>x for x,y in zip(before, after)))
            # On the reviewed trajectory the two encodings coincide on every
            # non-triggering step. Reconstruct the matched comparison over all 50.
            series = [r for r in totals if r["case"] == "reject5" and r["arm"] == "review"
                      and ds in ("pooled", r["dataset"])]
            col = "mae" if metric == "mae" else "aggregate_mae"
            final = mean(r[col] for r in series)
            initial = final + (sum(before)-sum(after))/sum(r["rounds"] for r in series)
            row.update(all_before=initial, all_after=final, all_reduction_pct=100*(1-final/initial))
            changes.append(row)
    return {"summary.csv": totals, "paired.csv": paired, "effect.csv": changes}


def check_crypto(root, events):
    rows = read(root/"crypto/attempts.csv")
    require(len({r["session"] for r in rows}) == len(rows), "session reuse")
    by = defaultdict(list)
    for row in rows:
        by[row["dataset"], row["seed"], int(row["rep"]), row["arm"]].append(row)
    tasks = list(product(DATASETS, map(str, range(101, 106))))
    require(set(by) == {(*k,rep,a) for k in tasks for rep in (1,2) for a in ARMS}, "encrypted grid")
    changes = {(r["dataset"],r["seed"]): (int(r["initial"]),int(r["final"]))
               for r in events if r["step"] == "2"}
    matched = []
    for k in tasks:
        retry = k in changes
        anchor = by[*k,1,"dynamic"][0]
        seen = {}
        for rep in (1,2):
            require(sorted(int(by[*k,rep,a][0]["position"]) for a in ARMS) == [1,2,3], "order")
            for a in ARMS:
                attempts = by[*k,rep,a]
                require(int(attempts[0]["position"])+int(by[*k,3-rep,a][0]["position"]) == 4,
                        "reverse order")
                scales = [64] if a == "fixed64" else [int(anchor["scale"])]
                if retry and a == "review":
                    require(changes[k][0] == scales[0], "provisional mismatch")
                    scales.append(changes[k][1])
                require([int(r["scale"]) for r in attempts] == scales, "retry mismatch")
                for i,r in enumerate(attempts,1):
                    require(int(r["attempt"]) == i and all(r[f] == anchor[f]
                            for f in ("model","delta","mass")), "unmatched input")
                    require(r["admitted"] == "1 2 3 4" and int(r["mass"]) > 0, "roster")
                    require(tuple(int(r[f]) for f in ("vector_B","proof_B","sealed_B")) ==
                            payload(6-i), "payload mismatch")
                    require(isfinite(float(r["elapsed_ms"])) and
                            0 < float(r["wall_ms"]) <= float(r["elapsed_ms"]), "timing")
                    if i < len(attempts):
                        require(r["outcome"] == "retry" and not r["sum_sha256"] and
                                r["sent"] == r["valid"] == r["key_rows"] == "0", "early release")
                    else:
                        require(r["outcome"] == "ok" and len(r["sum_sha256"]) == 64 and
                                r["sent"] == r["valid"] == "4" and r["key_rows"] == "2", "release")
                        require(seen.setdefault(r["scale"],r["sum_sha256"]) == r["sum_sha256"],
                                "weighted sum drift")
                matched.append(dict(dataset=k[0], seed=k[1], repeat=rep, arm=a, trigger=int(retry),
                                    attempts=len(attempts), final_scale=scales[-1],
                                    elapsed_ms=sum(float(r["elapsed_ms"]) for r in attempts),
                                    payload_B=sum(sum(payload(6-j)) for j in range(1,len(attempts)+1))))
    costs = []
    for trigger, a in product((0,1), ARMS):
        group = [r for r in matched if r["trigger"] == trigger and r["arm"] == a]
        if not group:
            continue
        require(len(set(r["payload_B"] for r in group)) == 1, "inconsistent bytes")
        costs.append(dict(trigger=trigger, arm=a, inputs=len(group)//2, trials=len(group),
                          median_ms=median(r["elapsed_ms"] for r in group), payload_B=group[0]["payload_B"]))
    return {"sessions.csv": matched, "costs.csv": costs}


def analyze(root):
    by, events = check_training(root)
    return {**summarize(by, events), **check_crypto(root, events)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=HERE/"results")
    p.add_argument("--export", action="store_true", help="Write fresh derived CSVs in a new run")
    args = p.parse_args()
    files = analyze(args.root)
    if args.export:
        for filename, rows in files.items():
            save(args.root/filename, rows)
    for filename, rows in files.items():
        expected = [{k:str(v) for k,v in r.items()} for r in rows]
        require(read(args.root/filename) == expected, "stale output: "+filename)
    if args.root.resolve() == (HERE/"results").resolve():
        for line in (HERE/"SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ",1)
            require(sha256((HERE/name).read_bytes()).hexdigest() == digest, "changed file "+name)
    print("PASS",sum(r["rounds"] for r in files["summary.csv"]), "plaintext rounds,",
          sum(r["retries"] for r in files["summary.csv"]), "retries,",
          len(files["sessions.csv"]), "encrypted trials,",
          sum(r["attempts"] for r in files["sessions.csv"]), "encrypted attempts")


if __name__ == "__main__":
    main()
