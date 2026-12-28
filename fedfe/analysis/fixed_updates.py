"""Check equal-update training records and report within-seed budget and method contrasts."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t as student

from fedfe.analysis.analyse import check
from fedfe.analysis.analysis_compare import scores
from fedfe.analysis.convergence import DATASETS, METHODS, VISION, availability, design, payload_bytes
from fedfe.analysis.fixed_updates_report import report_markdown
from fedfe.analysis.paper_tables import method_label
from fedfe.analysis.scaling import read_csv, write_csv
from fedfe.paths import RESULTS
from fedfe.range_check.policy import PROFILES

ARCHIVE = RESULTS / "fixed_updates"
ENDPOINTS = ("contacts", "updates")
METRICS = ("accuracy_pct", "common_accuracy_pct", "macro_f1_pct")


def schedules(cfg, published=False):
    target, cap, rate = cfg["target"], cfg["cap"], cfg["rate"]
    check(type(target) is int and type(cap) is int and 1 <= target <= cap and type(rate) is int,
          "Invalid update budget")
    plan = dict(cfg, attempts=cap, rates=[0, rate] if rate else [0])
    design(plan, published=False)
    if published:
        check(cfg["datasets"] == list(DATASETS) and cfg["seeds"] == list(range(101, 111))
              and (target, cap) == (50, 2000), "Published fixed-update design changed")
    full, _ = availability(dict(plan, rates=[rate]))
    paths, rows = {}, []
    for seed in cfg["seeds"]:
        masks, links = full[seed, rate]
        times = [i for i, count in enumerate(links, 1) if count]
        check(len(times) >= target, f"Seed {seed} cannot finish by the cap")
        stop = times[target - 1]
        paths[seed] = (masks[:stop], links[:stop])
        per_client = {f"client_{i+1}_updates": sum(masks[t-1][i] == "1" for t in times[:target])
                      for i in range(5)}
        rows.append(dict(seed=seed, drop_pct=rate, budget=target, commits_at_budget=sum(i <= target for i in times),
                         attempts_to_target=stop, extra_contacts=stop-target, client_updates=sum(links[:stop]),
                         **per_client))
    return paths, rows


def check_trace(folder, paths):
    traces = defaultdict(list)
    for row in read_csv(folder / "rounds.csv"):
        traces[int(row["seed"])].append(row)
    check(traces.keys() == paths.keys(), "Schedule seed grid changed")
    for seed, (masks, links) in paths.items():
        check(len(traces[seed]) == len(masks), "Incorrect stopping time")
        commits = 0
        for attempt, (row, mask, count) in enumerate(zip(traces[seed], masks, links, strict=True), 1):
            commits += bool(count)
            check(int(row["attempt"]) == attempt and row["online"] == mask
                  and int(row["commits"]) == commits, "Wrong online mask or commit count")
            profile, peak = int(row["profile"]), int(row["peak"])
            if count:
                check(1 <= profile <= len(PROFILES) and 0 <= peak <= PROFILES[profile-1][1],
                      "Unexpected quantization record")
            else:
                check(profile == peak == 0, "Update without quorum")


def read_endpoints(folder, ds, paths, target):
    hist = defaultdict(list)
    for row in read_csv(RESULTS / "dynamic" / ds / "sites.csv"):
        hist[int(row["seed"])].append([int(n) for n in row["eval_counts"].split()])
    records = {}
    for row in read_csv(folder / "endpoints.csv"):
        seed, which, method = int(row["seed"]), row["endpoint"], row["method"]
        key = seed, which, method
        check(seed in paths and which in ENDPOINTS and method in METHODS and key not in records,
              "Duplicate or invalid endpoint")
        links = paths[seed][1]
        n = target if which == "contacts" else len(links)
        commits = sum(bool(v) for v in links[:n])
        up, down = (v * sum(links[:n]) for v in payload_bytes(ds, method))
        check((int(row["attempts"]), int(row["commits"])) == (n, commits), "Wrong endpoint time")
        check((int(row["up_B"]), int(row["down_B"])) == (up, down), "Model payload mismatch")
        counts = np.sum(hist[seed], axis=0)
        cm = np.array([int(x) for x in row["assigned"].split()]).reshape(len(counts), len(counts))
        common = [int(x) for x in row["common_correct"].split()]
        size = int(counts.sum())
        check((cm >= 0).all() and np.array_equal(cm.sum(axis=1), counts), "Invalid confusion matrix")
        check(len(common) == 5 and all(0 <= v <= size for v in common), "Invalid complete-set counts")
        if method in ("FedAvg", "FedProx"):
            check(common == [cm.trace()] * 5, "Inconsistent global model evaluation")
        acc, f1 = scores(cm)
        records[key] = dict(attempts=n, commits=commits, up_B=up, down_B=down, total_B=up+down,
                            accuracy_pct=float(acc), common_accuracy_pct=100*mean(common)/size,
                            macro_f1_pct=float(f1))
    for seed, (_, links) in paths.items():
        for m in METHODS:
            check(all((seed, e, m) in records for e in ENDPOINTS), "Missing endpoint")
            if len(links) == target:
                check(records[seed, "updates", m] == records[seed, "contacts", m],
                      "Different scores at identical stopping times")
    return records


def reconcile(ds, cfg, records):
    """Compare the new endpoints with the earlier contact and single-method retry studies."""
    rate, target = cfg["rate"], cfg["target"]
    # Compare any endpoint covered by the published 50-contact curves.
    if target <= 50:
        previous = {(int(r["seed"]), int(r["attempt"])): r
                    for r in read_csv(RESULTS / "convergence" / ds / "correct.csv")
                    if int(r["drop_pct"]) == rate}
        size = sum(int(r["n_eval"]) for r in read_csv(RESULTS / "dynamic" / ds / "sites.csv")
                   if int(r["seed"]) == cfg["seeds"][0])
        for (seed, endpoint, method), rec in records.items():
            n = rec["attempts"]
            if n <= 50:
                check(abs(rec["accuracy_pct"] - 100*int(previous[seed, n][method])/size) < 1e-8,
                      f"Accuracy differs from contact trace: {ds} {seed} {method} {endpoint}")
    if target != 50:
        return 0, 0
    contact = {(int(r["seed"]), r["method"]): r
               for r in read_csv(RESULTS / "dropout" / ds / "runs.csv") if int(r["drop_pct"]) == rate}
    retry = {(int(r["seed"]), r["endpoint"]): r for r in read_csv(RESULTS / "retry" / "runs.csv")
             if r["dataset"] == ds and int(r["drop_pct"]) == rate}

    def match(fresh, old):
        check(all(abs(fresh[k] - float(old[k])) < 1e-8 for k in ("attempts", "commits", *METRICS)),
              f"Archived endpoint differs for {ds}, seed {old['seed']}, {old['method']}")

    contacts = retries = 0
    for seed in cfg["seeds"]:
        if rate <= 50:
            for m in METHODS:
                match(records[seed, "contacts", m], contact[seed, m])
                contacts += 1
        if rate == 20:
            for endpoint, previous in zip(ENDPOINTS, ("attempt50", "commit50"), strict=True):
                match(records[seed, endpoint, "Dynamic5"], retry[seed, previous])
                retries += 1
    return contacts, retries


def paired(deltas):
    """Differences in percentage points paired by seed. Leave single-seed intervals blank."""
    delta = mean(deltas)
    n = len(deltas)
    low = high = ""
    if n > 1:
        half = float(student.ppf(.975, n-1)) * stdev(deltas) / n**.5
        low, high = round(delta-half, 6), round(delta+half, 6)
    return dict(n_pairs=n, delta_pp=round(delta, 6), ci95_low_pp=low, ci95_high_pp=high,
                wins=sum(x > 1e-9 for x in deltas), ties=sum(abs(x) <= 1e-9 for x in deltas),
                losses=sum(x < -1e-9 for x in deltas))


def summarize(ds, cfg, records):
    seeds, rate = cfg["seeds"], cfg["rate"]
    meta = dict(dataset=ds, eval_split="test" if ds in VISION else "validation",
                drop_pct=rate, target=cfg["target"])
    summary, contrasts = [], []
    for method in METHODS:
        for which in ENDPOINTS:
            values = [records[s, which, method] for s in seeds]
            row = dict(**meta, method=method_label(method), endpoint=which, seeds=len(seeds))
            for field in ("attempts", "commits", "up_B", "down_B", "total_B", *METRICS):
                numbers = [v[field] for v in values]
                row["mean_" + field] = round(mean(numbers), 6)
                if field in METRICS:
                    row[field.replace("_pct", "_sd_pp")] = round(stdev(numbers), 6) if len(seeds)>1 else ""
            summary.append(row)
        for metric in METRICS:
            change = [records[s, "updates", method][metric] - records[s, "contacts", method][metric]
                      for s in seeds]
            contrasts.append(dict(**meta, metric=metric, method=method_label(method), reference=method_label(method),
                                  contrast="updates_minus_contacts", **paired(change)))
            if method != "Dynamic5":
                for which in ENDPOINTS:
                    gap = [records[s, which, "Dynamic5"][metric] - records[s, which, method][metric]
                           for s in seeds]
                    contrasts.append(dict(**meta, metric=metric, method=method_label("Dynamic5"),
                                          reference=method_label(method), contrast=which, **paired(gap)))
    # With no dropout, the archived 50 contacts are exactly 50 successful updates.
    if cfg["target"] == 50 and rate:
        control = {(int(r["seed"]), r["method"]): r
                   for r in read_csv(RESULTS / "dropout" / ds / "runs.csv") if int(r["drop_pct"]) == 0}
        for method in METHODS:
            base = [control[s, method] for s in seeds]
            check(all(int(r["commits"]) == int(r["attempts"]) == 50 for r in base), "Bad zero control")
            for metric in METRICS:
                diff = [records[s, "updates", method][metric] - float(control[s, method][metric]) for s in seeds]
                contrasts.append(dict(**meta, metric=metric, method=method_label(method),
                                      reference=method_label(method), contrast="updates_minus_no_drop", **paired(diff)))
    return summary, contrasts


def compute(folders, *, published=False):
    summary, contrasts, budget, hashes = [], [], [], {}
    contacts = retries = 0
    axes = None
    rates = []
    for root in folders:
        check((root / "finished.txt").read_text().strip() == "Complete", "Incomplete experiment")
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        paths, table = schedules(cfg, published)
        current = cfg["datasets"], cfg["seeds"], cfg["target"]
        if axes is None:
            axes = current
        check(axes == current and cfg["rate"] not in rates, "Mismatched axes or duplicate rate")
        rates.append(cfg["rate"])
        budget.extend(table)
        for ds in cfg["datasets"]:
            folder = root / ds
            check_trace(folder, paths)
            records = read_endpoints(folder, ds, paths, cfg["target"])
            c, r = reconcile(ds, cfg, records)
            contacts += c
            retries += r
            rows, paired_rows = summarize(ds, cfg, records)
            summary.extend(rows)
            contrasts.extend(paired_rows)
            for name in ("rounds.csv", "endpoints.csv"):
                hashes[f"{cfg['rate']}/{ds}/{name}"] = sha256((folder / name).read_bytes()).hexdigest()
    check(axes is not None and (not published or rates == [20, 40]), "Missing experiment rate")
    datasets, seeds, target = axes
    multiplicity = len(datasets) * len(METHODS)
    report = dict(status="PASS", target=target, rates=rates, schedules=len(budget),
                  trajectories=multiplicity*len(budget), successful_updates=multiplicity*len(budget)*target,
                  contacts=multiplicity*sum(r["attempts_to_target"] for r in budget),
                  matched_contacts=contacts, matched_retry_endpoints=retries, raw_sha256=hashes)
    return {"summary.csv": summary, "paired.csv": contrasts, "schedule.csv": budget}, report


def audit(folders=None):
    published = not folders
    if published:
        folders = [ARCHIVE / "20", ARCHIVE / "40"]
    tables, report = compute(folders, published=published)
    if published:
        for name, rows in tables.items():
            expected = [{k: str(v) for k, v in row.items()} for row in rows]
            check(read_csv(ARCHIVE / name) == expected, f"Stale {name}")
        check((ARCHIVE / "tables.md").read_text(encoding="utf-8") == report_markdown(tables), "Stale paper tables")
        check(json.loads((ARCHIVE / "audit.json").read_text(encoding="utf-8")) == report, "Stale audit")
    return tables, report


def export(out, tables, report):
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in [*tables, "audit.json", "tables.md"]):
        raise FileExistsError("Choose a directory without previous exports")
    for name, rows in tables.items():
        write_csv(out / name, rows)
    (out / "tables.md").write_text(report_markdown(tables), encoding="utf-8", newline="\n")
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*", help="One folder per distinct rate, with shared axes")
    parser.add_argument("--export", type=Path, help="Write summary, contrasts, schedules and checksums")
    parser.add_argument("--plot", type=Path, help="Compare the two stopping rules in a new SVG")
    args = parser.parse_args()
    tables, report = audit(args.folders)
    if args.export:
        export(args.export, tables, report)
    if args.plot:
        from fedfe.analysis.fixed_updates_plot import draw
        draw(tables, args.plot)
    print(json.dumps(report, indent=2))
