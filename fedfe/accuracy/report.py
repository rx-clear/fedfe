"""Recompute metrics from retained scores and the actual evaluation population."""

import json

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

from fedfe.range_check import fixed31

from .components import COMPONENTS
from .gaussian import COMBINED, GAUSSIAN, attackers, disturb
from .protocol import ALL, QUANT
from .runner import sha

GROUP = [
    "dataset",
    "split",
    "model",
    "alpha",
    "method",
    "execution",
    "case",
    "target",
    "rounds",
    "task",
]
METRICS = [
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "recall",
    "auroc",
    "auprc",
    "worst_acc",
    "mean_site_acc",
    "peer3_accuracy",
    "all_accuracy",
    "ordinal_mae",
    "kappa",
    "mean_mae",
    "verify_ms",
    "proof_ms",
    "crypto_ms",
    "crypto_payload_B",
    "upload_B",
    "step_s",
    "first_80",
    "accuracy_auc",
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def scores(y, p, task):
    multi = task == "multi"
    predicted = p >= 0.5 if multi else p.argmax(1)
    if multi:
        actual = y.astype(bool)
        decisions = predicted
    else:
        actual = np.eye(p.shape[1], dtype=bool)[y]
        decisions = np.eye(p.shape[1], dtype=bool)[predicted]
    hits = (actual & decisions).sum(0)
    n = actual.sum(0)
    denom = n + decisions.sum(0)
    f1 = 2 * hits[denom > 0] / denom[denom > 0]
    recall = hits[n > 0] / n[n > 0]
    fields = {
        "accuracy": 100 * (predicted == y).mean(),
        "macro_f1": 100 * f1.mean() if len(f1) else None,
        "balanced_accuracy": 100 * recall.mean() if not multi else None,
        "recall": 100 * (hits[1] / n[1] if not multi and len(n) == 2 and n[1] else recall.mean())
        if len(recall)
        else None,
    }
    if not multi and len(n) == 2 and not n[1]:
        fields["recall"] = None
    labels = [1] if not multi and len(n) == 2 else range(len(n))
    auc = []
    ap = []
    for k in labels:
        if 0 < n[k] < len(y):
            auc.append(roc_auc_score(actual[:, k], p[:, k]))
            ap.append(average_precision_score(actual[:, k], p[:, k]))
    fields.update(
        auc_labels=len(auc), auroc=np.mean(auc) if auc else None, auprc=np.mean(ap) if ap else None
    )
    if task == "ordinal":
        fields["ordinal_mae"] = abs(predicted - y).mean()
        fields["kappa"] = cohen_kappa_score(y, predicted, weights="quadratic", labels=np.arange(len(n)))
    return fields


def probabilities(path, cfg, rec, *, gaussian=False):
    f = path.parent / "predictions.npz"
    require(sha(f) == rec["prediction_sha256"], str(f))
    with np.load(f, allow_pickle=False) as f:
        y, p, s = (f[k] for k in ("y", "p", "site"))
    require(
        len(p) == len(y) == len(s) and np.array_equal(s, np.repeat(ALL, cfg["eval_n"])),
        "site allocation",
    )
    require(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "bad scores")
    if y.ndim == 1:
        require(np.allclose(p.sum(1), 1), "probabilities")
    pred = p.argmax(1) if y.ndim == 1 else p >= 0.5
    keep = s != cfg["target"]
    metrics = scores(y[keep], p[keep], cfg["task"])
    if gaussian:
        # Fixed population that excludes both possible disruptors, also on clean trajectories.
        other = np.array([i not in attackers("gauss_two", cfg["target"]) for i in ALL])
        keep3 = other[s.astype(int) - 1]
        metrics["peer3_accuracy"] = 100 * (pred[keep3] == y[keep3]).mean()
        metrics["peer3_n"] = int(keep3.sum())
    site_acc = [(pred[s == i] == y[s == i]).mean() * 100 for i in ALL if i != cfg["target"]]
    for i in ALL:
        metrics[f"site{i}_n"] = int(sum(s == i))
        metrics[f"site{i}_acc"] = 100 * (pred[s == i] == y[s == i]).mean()
    metrics.update(
        mean_site_acc=np.mean(site_acc),
        worst_acc=min(site_acc),
        all_accuracy=(pred == y).mean() * 100,
        peer_n=sum(keep),
    )
    require(abs(metrics["accuracy"] - rec["rows"][-1]["peer_acc"]) < 1e-7, "final score differs")
    require(abs(metrics["all_accuracy"] - rec["rows"][-1]["all_acc"]) < 1e-7, "full score differs")
    return metrics


def check_gaussian(c, row):
    """Replay the noise tape. Recompute quantization on attacked rows before admission."""
    case, step, target = c["case"], row["step"], c["target"]
    if step == 1 or case not in GAUSSIAN:
        require("noise_sha256" not in row, "noise on clean round")
        return set()
    ids = attackers(case, target)
    if c["method"] not in QUANT:
        # A full ResNet upload can exceed ten million parameters. Rebuild one vector at a time.
        import hashlib

        from .gaussian import STRENGTH, draw

        h = hashlib.sha256()
        for i in ids:
            h.update(draw(case, c["seed"], step, i, row["attack_dim"]).astype(">f8").tobytes())
        require(
            row["attacked"] == " ".join(map(str, ids))
            and row["sigma"] == STRENGTH[case]
            and row["noise_sha256"] == h.hexdigest(),
            "Gaussian floating-point tape",
        )
        return set()
    values = np.zeros((5, row["attack_dim"]), dtype=np.float64)
    if case == "gauss_add" and "first_scale" in row:
        values[target - 1] = row["pre_noise"]
    values, expected = disturb(values, case, c["seed"], step, target)
    require(all(row.get(k) == v for k, v in expected.items()), "Gaussian tape")
    if "first_scale" not in row:
        return set()
    submitted = fixed31.encode(values[np.array(ids) - 1], row["first_scale"])
    outside = {i for i, v in zip(ids, submitted) if (abs(v) > 31).any()}
    observed = set(map(int, row["outside"].split()))
    require(outside == observed.intersection(ids), "Gaussian outside")
    require(c["method"] == "fixed128" or observed == outside, "honest adaptive submission")
    require(
        row["attack_max_q"] == int(abs(submitted).max())
        and row["out_coordinates"] == int((abs(submitted) > 31).sum()),
        "Gaussian coordinates",
    )
    require(row["proxy_submissions"] == (len(observed) if c["method"] == "pf-g1" else 0), "proxy count")
    return observed


def check_rows(c, r, seen):
    rows = r["rows"]
    require([a["step"] for a in rows] == list(range(1, len(rows) + 1)), "round sequence")
    ok = r["status"] == "completed"
    require(
        (ok and len(rows) == c["rounds"] and all(x["committed"] for x in rows))
        or (
            not ok
            and all(x["committed"] for x in rows[:-1])
            and rows[-1]["committed"] == 0
            and r["status"] == rows[-1]["status"]
        ),
        "bad endpoint",
    )
    for row in rows:
        outside = check_gaussian(c, row)
        if c["method"] not in QUANT or row["status"] == "preflight_no_fit":
            continue
        admitted = list(map(int, row["admitted"].split()))
        invalid = set(map(int, row["invalid"].split()))
        require(len(admitted) == len(set(admitted)) and set(admitted) <= set(ALL), "roster")
        case = "clean" if row["step"] == 1 else c["case"]
        case = COMBINED.get(case, case)
        if c["method"] != "fixed128" or c["case"] in GAUSSIAN and row["step"] > 1:
            bad = (
                {c["target"]}
                if case.startswith("overflow") or case in ("bad_share", "invalid_proof")
                else set()
            )
            if case == "overflow_2":
                bad.add(max(set(ALL) - bad))
            bad.update(outside)
            expect = set(ALL) if c["method"] == "unchecked" else set(ALL) - bad
            require(invalid == bad and admitted == sorted(expect), "scenario decision")
            expected = (
                "insufficient_contributors"
                if len(expect) < 4
                else ("key_rejected" if case == "bad_key" else "ok")
            )
            require(
                row["status"] == expected and bool(row["committed"]) == (expected == "ok"),
                "scenario endpoint",
            )
        require(
            row["invalid_submissions"] == len(invalid) and row["valid_submissions"] == 5 - len(invalid),
            "decision denominators",
        )
        require(
            row["wrong_accept"] == len(invalid.intersection(admitted))
            and row["wrong_reject"] == len(set(ALL) - set(admitted) - invalid),
            "invalid decision count",
        )
        if c["method"] != "unchecked":
            require(not invalid.intersection(admitted), "admission")
        if row["committed"]:
            require(
                len(admitted) >= 4 and row["weight"] == sum(c["weights"][j - 1] for j in admitted),
                "weight or admission",
            )
            require(bool(row["z_digest"]) and row["scale"] >= row["first_scale"], "aggregation")
        else:
            require("z_digest" not in row, "output on stopped round")
        if c["method"] == "pf-g1":
            if row["committed"]:
                require(
                    row["key_rows"] == 2
                    and row["valid_replies"] == len(admitted) - int(case in ("bad_reply", "dropout")),
                    "key or quorum",
                )
                require(
                    row["response_sent"] == len(admitted) - int(case == "dropout"),
                    "incorrect response count",
                )
            if case == "bad_key":
                require(row.get("key_failed") == 1, "key failure missing")
            elif row["status"] == "insufficient_contributors":
                require(row["response_sent"] == 0, "early release")
            if case != "bad_key":
                require(len(row["sessions"].split()) == row["attempts"], "attempts")
            for session in row.get("sessions", "").split():
                require(session not in seen, "repeated session")
                seen.add(session)


def read(out):
    config = json.loads((out / "config.json").read_text())
    raw = []
    rounds = []
    checks = []
    seen = set()
    gaussian = any((out / "raw").glob("*/*/*/*/gauss*/record.json"))
    records = {}
    cohorts = {}
    for path in sorted((out / "raw").rglob("record.json")):
        r = json.loads(path.read_text())
        c = r["config"]
        require(
            path.parent.relative_to(out / "raw").parts
            == (c["dataset"], str(c["alpha"]), str(c["seed"]), c["method"], c["case"]),
            "run path not consistent with configuration",
        )
        key = (c["dataset"], c["alpha"], c["seed"])
        require(all(c[k] == v for k, v in config.items()), "mixed training settings")
        require(c["signature"] == cohorts.setdefault(key, c["signature"]), "mixed partitions")
        require(
            sha(out / "splits" / key[0] / str(key[1]) / f"{key[2]}.npz") == c["split_sha"],
            "split checksum",
        )
        check_rows(c, r, seen)
        k = (*key, c["method"], c["case"])
        require(k not in records, "duplicate run")
        records[k] = r
        meta = {i: c[i] for i in GROUP + ["seed", "signature"]}
        steps = r["rows"]
        good = r["status"] == "completed"
        item = dict(
            **meta,
            status=r["status"],
            completed=int(good),
            commits=sum(x["committed"] for x in steps),
            retries=sum(x.get("attempts") == 2 for x in steps),
            model_digest=r.get("model_digest"),
            target_weight_pct=100 * c["weights"][c["target"] - 1] / sum(c["weights"]),
        )
        for field in [
            "step_s",
            "verify_ms",
            "proof_ms",
            "crypto_ms",
            "crypto_payload_B",
            "upload_B",
            "mae",
        ]:
            v = [x[field] for x in steps if x.get(field) is not None]
            item[field if field != "mae" else "mean_mae"] = np.mean(v) if v else None
        if c["case"] in GAUSSIAN:
            active = [x for x in steps if x["step"] > 1]
            if active:
                item["attack_dim"] = active[0]["attack_dim"]
                item["sigma"] = active[0]["sigma"]
                item["attacked_submissions"] = sum(len(x["attacked"].split()) for x in active)
            if c["method"] in QUANT:
                checked = [x for x in active if "outside" in x]

                def count(field, checked=checked):
                    return sum(len(set(x[field].split()) & set(x["attacked"].split())) for x in checked)

                item.update(
                    checked_targets=count("attacked"),
                    outside_submissions=count("outside"),
                    attacker_admitted=count("admitted"),
                    proxy_submissions=sum(x["proxy_submissions"] for x in checked),
                    scale512_rounds=sum(x["first_scale"] == 512 for x in checked),
                    scale_rounds=len(checked),
                )
        if c["method"] in QUANT and c["method"] not in COMPONENTS:
            for field in ("wrong_accept", "wrong_reject", "invalid_submissions", "valid_submissions"):
                item[field] = sum(x[field] for x in steps)
        item["attempted_rounds"] = len(steps)
        if c["method"] == "pf-g1":
            active = [x for x in steps if x["step"] > 1]
            item["key_checks_ok"] = sum(x.get("key_rows") == 2 for x in active)
            item["bad_key_stops"] = sum(x.get("key_failed", 0) for x in active)
            item["post_warmup_commits"] = sum(x["committed"] for x in active)
            item["response_rejections"] = sum(
                x["response_sent"] - x["valid_replies"]
                for x in active
                if x.get("valid_replies") is not None
            )
            item["post_warmup_rounds"] = len(active)
        if good:
            item.update(probabilities(path, c, r, gaussian=gaussian))
            curve = [(x["step"], x["peer_acc"]) for x in steps if "peer_acc" in x]
            if len(curve) > 1:
                x, y = map(np.asarray, zip(*curve))
                item["accuracy_auc"] = np.trapezoid(y, x) / (x[-1] - x[0])
                item["first_80"] = next((i for i, a in curve if a >= 80), None)
        raw.append(item)
        rounds.extend(
            [
                {
                    **{k: meta[k] for k in ["dataset", "method", "seed", "alpha", "case", "execution"]},
                    **row,
                }
                for row in steps
            ]
        )
    for (ds, a, s, m, case), r in records.items():
        if m not in ("pf-g1", *COMPONENTS):
            continue
        # Match equal accepted sets and training state. A bad reply or post-freeze
        # dropout leaves the contributing set intact. A proof/share failure excludes the target.
        ref_case = {
            "gauss_reply": "gauss_bound",
            "gauss_dropout": "gauss_bound",
            "gauss_share": "overflow_1",
            "gauss_proof": "overflow_1",
            "bad_reply": "clean",
            "dropout": "clean",
            "invalid_proof": "overflow_1",
            "bad_share": "overflow_1",
        }.get(case, case)
        ref = records.get((ds, a, s, "review", ref_case))
        if ref is None:
            continue
        same = ref.get("model_digest") == r.get("model_digest") and ref["status"] == r["status"]
        fields = ("z_digest", "admitted", "weight", "scale", "committed")
        require(len(ref["rows"]) == len(r["rows"]), "paired length")
        for x, y in zip(ref["rows"], r["rows"]):
            require(all(x.get(k) == y.get(k) for k in fields), "reference mismatch")
        require(same, "different final models")
        checks.append(
            {
                "dataset": ds,
                "alpha": a,
                "seed": s,
                "case": case,
                "method": m,
                "review_case": ref_case,
                "checked_steps": len(r["rows"]),
                "outputs": sum(x["committed"] for x in r["rows"]),
                "status": r["status"],
                "matched": True,
            }
        )
    require(bool(raw), "No runs")
    return (
        pd.DataFrame(raw),
        pd.DataFrame(rounds),
        pd.DataFrame(
            checks,
            columns=[
                "dataset",
                "alpha",
                "seed",
                "case",
                "method",
                "review_case",
                "checked_steps",
                "outputs",
                "status",
                "matched",
            ],
        ),
    )


def summarize(runs):
    rows = []
    for keys, frame in runs.groupby(GROUP, sort=True):
        row = dict(zip(GROUP, keys))
        row.update(
            n=len(frame),
            complete=int(frame.completed.sum()),
            completion_pct=frame.completed.mean() * 100,
            retries=int(frame.retries.sum()),
            attempted_rounds=int(frame.attempted_rounds.sum()),
            committed_rounds=int(frame.commits.sum()),
            aggregation_success_pct=100 * frame.commits.sum() / frame.attempted_rounds.sum(),
            committed_pct=100 * frame.commits.sum() / frame.rounds.sum(),
        )
        for field in [
            "attacked_submissions",
            "checked_targets",
            "outside_submissions",
            "attacker_admitted",
            "proxy_submissions",
            "scale_rounds",
            "scale512_rounds",
            "post_warmup_rounds",
            "post_warmup_commits",
            "key_checks_ok",
            "bad_key_stops",
            "response_rejections",
        ]:
            if field in frame and frame[field].notna().any():
                row[field] = int(frame[field].sum())
        for name in ["sigma", "attack_dim"]:
            if name in frame and frame[name].notna().any():
                require(frame[name].nunique() == 1, "Gaussian setting not constant")
                row[name] = frame[name].dropna().iloc[0]
        for k in METRICS:
            if k in frame:
                v = frame[k].dropna().astype(float)
                if len(v):
                    row[k] = v.mean()
                    row[k + "_sd"] = v.std(ddof=1)
        for top, base, field in [
            ("attacker_admitted", "checked_targets", "attack_accepted_pct"),
            ("outside_submissions", "checked_targets", "outside_pct"),
            ("scale512_rounds", "scale_rounds", "scale512_pct"),
            ("wrong_accept", "invalid_submissions", "invalid_accepted_pct"),
            ("wrong_reject", "valid_submissions", "valid_rejected_pct"),
        ]:
            if base in frame and frame[base].sum() > 0:
                row[field] = 100 * frame[top].sum() / frame[base].sum()
                row[base] = frame[base].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def pairs(r):
    result = []
    if "accuracy" not in r:
        return pd.DataFrame(columns=["dataset", "comparison", "n"])
    keys = ["dataset", "alpha", "seed", "signature"]
    for (ds, a), g in r.groupby(["dataset", "alpha"]):
        blocks = {(m, c): d.set_index(keys) for (m, c), d in g.groupby(["method", "case"])}
        for (m, c), x in blocks.items():
            comparisons = []
            if c != "clean":
                comparisons.append((m, "clean"))
            if c in ("gauss_bound", "gauss_fit", "gauss_low", "gauss_high", "gauss_add", "gauss_two"):
                comparisons.append((m, "gauss"))
            if m == "unchecked" and (c == "clean" or c in GAUSSIAN):
                comparisons.append(("FloatHead", c))
            if m == "initial":
                comparisons.append(("unchecked", c))
            if m in ("review", "pf-g1"):
                comparisons.extend(
                    (b, c)
                    for b, scenario in blocks
                    if scenario == c and b not in ("review", "pf-g1", *COMPONENTS)
                )
            if m in ("pf-g1", *COMPONENTS):
                comparisons.append(("review", c))
            for b, scenario in comparisons:
                if (b, scenario) not in blocks:
                    continue
                other = blocks[b, scenario]
                for metric in ["accuracy", "macro_f1", "peer3_accuracy"]:
                    if metric not in g:
                        continue
                    delta = (x[metric] - other[metric]).dropna().astype(float)
                    n = len(delta)
                    mean = delta.mean() if n else np.nan
                    radius = t.ppf(0.975, n - 1) * delta.std(ddof=1) / np.sqrt(n) if n >= 2 else np.nan
                    result.append(
                        {
                            "dataset": ds,
                            "alpha": a,
                            "method": m,
                            "case": c,
                            "reference": b,
                            "ref_case": scenario,
                            "metric": metric,
                            "n": n,
                            "planned_union": len(x.index.union(other.index)),
                            "delta_pp": mean,
                            "lo95_pp": mean - radius,
                            "hi95_pp": mean + radius,
                            "exploratory": n < 10,
                            "drop_pp": -mean if b == m and scenario == "clean" else None,
                        }
                    )
    return pd.DataFrame(result) if result else pd.DataFrame(columns=["dataset", "comparison", "n"])


def build(out, audit=False):
    raw, rounds, checks = read(out)
    folder = out / "report"
    tables = {
        "per_seed": raw,
        "rounds": rounds,
        "summary": summarize(raw),
        "paired": pairs(raw),
        "agreement": checks,
    }
    plans = [
        dict(job=p.parent.name, **t)
        for p in sorted((out / "jobs").glob("*/plan.json"))
        for t in json.loads(p.read_text())
    ]
    tables["jobs"] = pd.DataFrame(
        plans, columns=["job", "dataset", "alpha", "seed", "method", "case", "result"]
    )
    # A common 3-seed cohort keeps the 30-seed extension out of head-to-head figures.
    primary = raw[raw.seed.isin([101, 102, 103])]
    tables["core_seeds"] = summarize(primary) if len(primary) else tables["summary"].iloc[:0]
    if audit:
        import io

        for name, df in tables.items():
            target = pd.read_csv(folder / (name + ".csv"), dtype=str, keep_default_na=False)
            expected = pd.read_csv(
                io.StringIO(df.to_csv(index=False, float_format="%.9g")),
                dtype=str,
                keep_default_na=False,
            )
            pd.testing.assert_frame_equal(target, expected)
        print("PASS: split digests, probabilities, decisions, paired outputs and seven tables")
    else:
        folder.mkdir(exist_ok=True)
        for name, df in tables.items():
            df.to_csv(folder / (name + ".csv"), index=False, float_format="%.9g")
        from .plots import plot

        plot(folder, tables)
    print(
        folder,
        len(raw),
        "runs;",
        raw.dataset.nunique(),
        "datasets;",
        raw.completed.sum(),
        "completed;",
        len(checks),
        "trajectory comparisons",
    )
