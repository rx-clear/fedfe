"""五客户端数值模拟。共享更新 H 的每个量化坐标都必须处于闭区间内。"""

import csv
from dataclasses import dataclass
from time import perf_counter
from statistics import mean, stdev
from collections import defaultdict
import numpy as np

from fedfe.core.model import (
    N,
    SCALE,
    LIMIT,
    MINIMUM,
    evaluate,
    initial,
    local_updates,
    make_data,
)
from fedfe.baselines.fedavg import fit_sites, average_models
from fedfe.core.output_data import save
from fedfe.range_check.policy import apply_personal, encode_round


def shared_changes(head_delta, private, candidates):
    """全参数共享时，对同一客户端发出的全部坐标统一选档和验收。"""
    parts = [head_delta]
    for index, start in enumerate(private[0]):
        parts.append(np.stack([(site[index] - start).ravel() for site in candidates]))
    return np.concatenate(parts, axis=1)


def site_ids(mask):
    return " ".join(str(i + 1) for i in np.flatnonzero(mask))


def rate(count, total):
    return 100 * count / total if total else ""


@dataclass(frozen=True)
class Variant:
    name: str
    personal: bool = False
    quantized: bool = False
    checked: bool = False


VARIANTS = {
    "local": Variant("Local"),
    "fedavg": Variant("FedAvg"),
    "fedprox": Variant("FedProx"),
    "matched": Variant("Matched float"),
    "global_q": Variant("Global Q + range", quantized=True, checked=True),
    "personal_float": Variant("Personal float", personal=True),
    "personal_unchecked": Variant("Personal Q only", personal=True, quantized=True),
    "personal_q": Variant("Personal Q + range", personal=True, quantized=True, checked=True),
}
COMPARISON = [
    "local",
    "fedavg",
    "fedprox",
    "matched",
    "global_q",
    "personal_float",
    "personal_unchecked",
    "personal_q",
]
ROBUSTNESS = ["fedavg", "fedprox", "global_q", "personal_unchecked", "personal_q"]
SWEEP = ["fedavg", "global_q", "personal_q"]
METHODS = {"fedavg": ["fedavg"], "compare": COMPARISON, "robust": ROBUSTNESS, "sweep": SWEEP}
CURVES = ["local", "fedavg", "fedprox", "personal_float", "personal_q"]


def distribute_labels(data, bad, classes):
    """异常站点只修改训练标签，测试样本及测试标签保留原值。"""
    return [(x, (y + 1) % classes if bad[i] else y, tx, ty) for i, (x, y, tx, ty) in enumerate(data)]


def submit_changes(local, head, private, method, seed, t, options):
    if method in ("fedavg", "fedprox", "local"):
        models = fit_sites(head, private, local, method, seed, t, options)
        return np.stack([m[0] for m in models]), [m[1:] for m in models]
    steps, candidates = local_updates(local, head, private)
    return steps, candidates


def step_model(local, head, private, weights, method, seed, t, options, scenario, bad, *, diagnostics=None):
    """返回本轮候选状态和核验结果。调用方在人数不足时丢弃全部候选。"""
    variant = VARIANTS[method]
    fitted, candidates = submit_changes(local, head, private, method, seed, t, options)
    accepted_range = np.ones(N, dtype=bool)
    if method == "local":
        return fitted, candidates, accepted_range

    standard = method in ("fedavg", "fedprox")
    if standard and scenario not in ("flip", "overflow"):
        layers = average_models([(fitted[i], *candidates[i]) for i in range(N)], weights)
        return layers[0], [layers[1:]] * N, accepted_range
    changes = (fitted - head).reshape(N, -1) if standard else fitted
    if variant.quantized:
        if not variant.personal:
            changes = shared_changes(changes, private, candidates)
        batch = encode_round(
            changes,
            mode=getattr(options, "quantization", "dynamic"),
            scale=getattr(options, "scale", None),
            limit=getattr(options, "limit", None),
        )
        if diagnostics is not None:
            diagnostics.update(batch.diagnostics())
        sent = batch.values
        scale = batch.scale
    else:
        sent = changes.copy()
        scale = 1
    # 先选档，再修改分类头的待上传坐标。接收方只依据实际提交值验收。
    if scenario == "flip":
        sent[bad, :head.size] *= -1
    elif scenario == "overflow":
        if variant.quantized:
            sent[bad, 0] = batch.limit + 1
        else:
            ref_scale = getattr(options, "scale", None) or SCALE
            ref_limit = getattr(options, "limit", None) or LIMIT
            sent[bad, 0] = (ref_limit + 1) / ref_scale
    if variant.checked:
        if variant.personal:
            return apply_personal(head, private, candidates, weights, batch)
        accepted_range = batch.accepted()
    include = accepted_range
    if int(include.sum()) < MINIMUM:
        return head, private, accepted_range
    mass = weights[include].sum()
    average = (weights[include] @ sent[include]) / (mass * scale)
    new_head = head + average[:head.size].reshape(head.shape)
    if variant.personal:
        new_private = candidates
    elif variant.quantized:
        offset = head.size
        common = []
        for start in private[0]:
            part = average[offset:offset + start.size].reshape(start.shape)
            common.append(start + part)
            offset += start.size
        new_private = [tuple(common)] * N
    else:
        new_private = [average_models(candidates, weights)] * N
    return new_head, new_private, accepted_range


def simulate_variant(data, method, meta, options, bad_sites):
    local_only = method == "local"
    seed = meta["seed"]
    head, private = initial(data, meta["dataset"], seed)
    if local_only:
        head = np.repeat(head[None, :, :], N, axis=0)
    scenario = meta["scenario"]
    changed = (
        distribute_labels(data, bad_sites, 2 if head.shape[-1] == 1 else head.shape[-1])
        if scenario == "label"
        else data
    )
    weights = np.array([len(site[1]) for site in data], dtype=np.int64)
    # 干净场景也在相同的站点子集上报告分数，便于攻击前后配对。
    eval_ids = np.flatnonzero(~bad_sites)
    subset = [data[i] for i in eval_ids]
    events = []
    completed = 0
    status = "completed"
    start = perf_counter()
    counts = defaultdict(int)
    info = dict(**meta, method=method)
    for t in range(1, options.rounds + 1):
        affected = bad_sites if t >= 2 and scenario != "clean" else np.zeros(N, dtype=bool)
        active_scenario = scenario if t >= 2 else "clean"
        encoding = dict(
            quantization="", scale="", limit="", max_abs_before_clip="", clipped_coordinates=""
        )
        result = step_model(
            changed if t >= 2 else data,
            head,
            private,
            weights,
            method,
            seed,
            t,
            options,
            active_scenario,
            affected,
            diagnostics=encoding,
        )
        next_head, next_private, legal = result
        included = legal
        success = int(included.sum()) >= MINIMUM
        if t >= 2 and not local_only:
            counts["normal_total"] += int((~affected).sum())
            counts["normal_rejected"] += int((~affected & ~included).sum())
            counts["abnormal_total"] += int(affected.sum())
            counts["abnormal_rejected"] += int((affected & ~included).sum())
            counts["abnormal_committed"] += int((affected & included).sum()) if success else 0
        row = dict(
            **info,
            **encoding,
            round=t,
            committed=int(success),
            abnormal_ids=site_ids(affected),
            range_reject_ids=site_ids(~legal),
            accepted_ids=site_ids(included) if not local_only else "",
            included_ids=site_ids(included) if success and not local_only else "",
            committed_weight=int(weights[included].sum()) if success and not local_only else 0,
        )
        if success:
            head, private = next_head, next_private
            completed = t
            scores = evaluate(data, head, private)
            subset_accuracy = (
                evaluate(
                    subset, head[eval_ids] if local_only else head, [private[i] for i in eval_ids]
                )["accuracy"]
                if bad_sites.any()
                else scores["accuracy"]
            )
        else:
            status = "insufficient_contributors"
        row.update(
            accuracy=scores["accuracy"] if success else "",
            macro_f1=scores["macro_f1"] if success else "",
            worst_site_accuracy=scores["min_site_accuracy"] if success else "",
            control_sites_accuracy=subset_accuracy if success else "",
        )
        events.append(row)
        if not success:
            break
    finished = completed == options.rounds
    # 固定范围可能从首轮就无法提交，零次提交的运行没有准确率。
    record = dict(
        **info,
        status=status,
        completed_rounds=completed,
        stopped_at="" if finished else completed + 1,
        last_committed_accuracy=scores["accuracy"] if completed else "",
        final_accuracy=scores["accuracy"] if finished else "",
        final_macro_f1=scores["macro_f1"] if finished else "",
        final_worst_site_accuracy=scores["min_site_accuracy"] if finished else "",
        final_control_sites_accuracy=subset_accuracy if finished else "",
        normal_total=counts["normal_total"],
        normal_rejected=counts["normal_rejected"],
        abnormal_total=counts["abnormal_total"],
        abnormal_rejected=counts["abnormal_rejected"],
        abnormal_committed=counts["abnormal_committed"],
        wall_s=perf_counter() - start,
    )
    return events, record


def mean_or_blank(values):
    return mean(values) if values else ""


def stats(values):
    return mean_or_blank(values), stdev(values) if len(values) >= 2 else ""


GROUP = ("dataset", "split", "alpha", "scenario", "method")


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        groups[tuple(record[k] for k in GROUP)].append(record)
    rows = []
    for key, group in groups.items():
        completed = [r for r in group if r["status"] == "completed"]
        row = dict(zip(GROUP, key, strict=True))
        row.update(
            runs=len(group),
            completed=len(completed),
            completion_pct=rate(len(completed), len(group)),
            mean_completed_rounds=mean(r["completed_rounds"] for r in group),
            last_committed_accuracy_mean=mean_or_blank(
                [r["last_committed_accuracy"] for r in group if r["completed_rounds"]]
            ),
        )
        for metric in ("accuracy", "macro_f1", "worst_site_accuracy", "control_sites_accuracy"):
            row[metric + "_mean"], row[metric + "_sd"] = stats(
                [r["final_" + metric] for r in completed]
            )
        for metric in (
            "normal_total",
            "normal_rejected",
            "abnormal_total",
            "abnormal_rejected",
            "abnormal_committed",
        ):
            row[metric] = sum(r[metric] for r in group)
        row["honest_reject_pct"] = rate(row["normal_rejected"], row["normal_total"])
        row["abnormal_reject_pct"] = rate(row["abnormal_rejected"], row["abnormal_total"])
        row["abnormal_committed_pct"] = rate(row["abnormal_committed"], row["abnormal_total"])
        row["wall_s_mean"] = mean(r["wall_s"] for r in group)
        rows.append(row)
    return rows


def paired_rows(records):
    """仅比较两端都完成的相同种子，另记下未配对成功的分母。"""
    groups = defaultdict(dict)
    for r in records:
        groups[tuple(r[k] for k in GROUP)][r["seed"]] = r
    out = []
    for key, candidates in groups.items():
        ds, split, alpha, scenario, method = key
        against = []
        if method != "fedavg":
            against.append(("vs_fedavg", scenario, "fedavg"))
        comparators = {
            "global_q": ["matched"],
            "personal_float": ["matched"],
            "personal_unchecked": ["personal_float"],
            "personal_q": ["global_q", "personal_unchecked", "personal_float"],
        }
        for other in comparators.get(method, []):
            against.append(("ablation", scenario, other))
        if scenario != "clean":
            against.append(("vs_clean", "clean", method))
        for kind, other_scenario, other in against:
            baseline = groups.get((ds, split, alpha, other_scenario, other))
            if not baseline:
                continue
            shared = sorted(candidates.keys() & baseline.keys())
            both = [
                s for s in shared if candidates[s]["status"] == baseline[s]["status"] == "completed"
            ]
            row = dict(zip(GROUP, key, strict=True))
            row.update(
                contrast=kind,
                baseline=other,
                baseline_scenario=other_scenario,
                all_seeds=len(shared),
                paired_n=len(both),
                paired_seeds=" ".join(map(str, both)),
            )
            for metric in ("accuracy", "macro_f1", "control_sites_accuracy"):
                current = [candidates[s]["final_" + metric] for s in both]
                base = [baseline[s]["final_" + metric] for s in both]
                diff = [100 * (x - y) for x, y in zip(current, base, strict=True)]
                row[metric + "_candidate"] = mean_or_blank(current)
                row[metric + "_baseline"] = mean_or_blank(base)
                row[metric + "_delta_pp"], row[metric + "_delta_sd_pp"] = stats(diff)
            out.append(row)
    return out


def comparison_curves(folder, records, rounds):
    """每条精度线固定同一批完整运行，另逐轮计算所有种子的提交数。"""
    successes = defaultdict(set)
    seeds = defaultdict(set)
    measurements = defaultdict(dict)
    for r in records:
        ds, method = r["dataset"], r["method"]
        seeds[ds].add(r["seed"])
        if r["status"] == "completed":
            successes[ds, method].add(r["seed"])
    with (folder / "rounds.csv").open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["method"] in CURVES and int(row["committed"]):
                measurements[row["dataset"], row["method"], int(row["round"])][int(row["seed"])] = (
                    float(row["accuracy"])
                )
    rows = []
    for ds in seeds:
        shared = sorted(set.intersection(*(successes[ds, m] for m in CURVES)))
        for method in CURVES:
            for t in range(1, rounds + 1):
                values = measurements[ds, method, t]
                avg, sd = stats([values[s] for s in shared])
                rows.append(
                    dict(
                        dataset=ds,
                        method=method,
                        round=t,
                        runs=len(seeds[ds]),
                        committed=len(values),
                        paired_n=len(shared),
                        paired_seeds=" ".join(map(str, shared)),
                        accuracy_mean=avg,
                        accuracy_sd=sd,
                    )
                )
    save(folder, "paired_curves.csv", rows)
    return rows


def run_extended(folder, options, datasets):
    methods = METHODS[options.task]
    scenarios = ["clean"]
    bad_sites = np.zeros(N, dtype=bool)
    if options.task == "robust":
        scenarios.extend(options.attacks)
        bad_sites[np.array(options.bad_clients) - 1] = True
    if options.task == "sweep":
        partitions = [("iid", None)] + [("non_iid", alpha) for alpha in options.alphas]
    else:
        partitions = [(options.split, options.alpha if options.split == "non_iid" else None)]
    records = []
    allocations = []
    # 长任务按完成的种子写入逐轮日志，运行中可看到完整的上一组汇总。
    with (folder / "rounds.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = None
        for ds in datasets:
            for split, alpha in partitions:
                for pos, seed in enumerate(options.seeds, 1):
                    data = make_data(
                        ds, split, seed, options.full_pool, alpha if alpha is not None else 0.5
                    )
                    metadata = dict(
                        dataset=ds, split=split, alpha=alpha if alpha is not None else "", seed=seed
                    )
                    for i, (_, labels, _, test) in enumerate(data, 1):
                        counts = np.bincount(labels, minlength=2 if ds == "WDBC" else 10)
                        allocations.append(
                            dict(
                                **metadata,
                                client=i,
                                n_train=len(labels),
                                n_test=len(test),
                                label_counts=" ".join(map(str, counts.tolist())),
                            )
                        )
                    for scenario in scenarios:
                        for method in methods:
                            events, record = simulate_variant(
                                data,
                                method,
                                dict(**metadata, scenario=scenario),
                                options,
                                bad_sites,
                            )
                            if writer is None:
                                writer = csv.DictWriter(handle, fieldnames=list(events[0]))
                                writer.writeheader()
                            writer.writerows(events)
                            records.append(record)
                    handle.flush()
                    print(
                        f"{ds} {split} alpha={alpha} {pos}/{len(options.seeds)} seed={seed}",
                        flush=True,
                    )
                    if pos % 5 == 0 or pos == len(options.seeds):
                        save(folder, "allocation.csv", allocations)
                        save(folder, "runs.csv", records)
                        save(folder, "summary.csv", summarize(records))
                        save(folder, "paired.csv", paired_rows(records))
    summary = summarize(records)
    for row in summary:
        value = row["accuracy_mean"]
        avg = "n/a" if value == "" else f"{100*value:.2f}%"
        print(
            f"{row['dataset']} {row['split']} {row['alpha']} {row['scenario']} {row['method']:15}"
            f"  completed {row['completed']}/{row['runs']}  accuracy {avg}"
        )
    if options.task == "compare":
        curves = comparison_curves(folder, records, options.rounds)
    if not options.no_plot:
        from fedfe.analysis.study_plot import plot_results, plot_curves

        plot_results(folder, summary, options.task)
        if options.task == "compare":
            plot_curves(folder, curves)
