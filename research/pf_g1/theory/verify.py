"""Check PF-G1's finite review rules, measured payloads and public test sessions."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB.parents[1]))
USERS = (1, 2, 3, 4, 5)
SCALES = (512, 256, 128, 64)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def subsets(ids):
    for n in range(len(ids)+1):
        yield from combinations(ids, n)


def payload(n, d):
    blocks = (d+31)//32
    return 48*n*d, n*(928*d+96*blocks), 92*n*(n-1)


def check_payload(row, n, d):
    check(tuple(int(row[k]) for k in ("vector_B", "proof_B", "sealed_B")) == payload(n,d),
          "unexpected ciphertext, proof or packet length")


def rows(path):
    with (LAB/path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def archive():
    bench = rows("parallel/results/measures/raw.csv")
    attempts = rows("ablation/results/crypto/attempts.csv")
    check(Counter(int(r["dim"]) for r in bench) == {16: 24, 160: 24}, "benchmark coverage")
    for row in bench:
        check_payload(row, 5, int(row["dim"]))
    first = {}
    repeats = set()
    for row in attempts:
        key = tuple(row[f] for f in ("dataset", "seed", "rep", "arm"))
        if row["attempt"] == "1":
            check(key not in first and row["outcome"] in ("ok","retry"), "first decision")
            first[key] = row["outcome"]
            check_payload(row, 5, 16)
            if row["outcome"] == "retry":
                check(row["sent"] == "0" and not row["sum_sha256"], "early response")
        else:
            check(row["attempt"] == "2" and first[key] == "retry" and key not in repeats
                  and row["outcome"] == "ok", "unexpected retry")
            repeats.add(key)
            check_payload(row, 4, 16)
    check(len(first) == 90 and repeats == {k for k,v in first.items() if v=="retry"}
          and len(repeats) == 4, "encrypted trial coverage")
    return dict(benchmark=len(bench), encrypted_attempts=len(attempts),
                bytes_5x16=sum(payload(5,16)), bytes_4x16=sum(payload(4,16)),
                bytes_5x160=sum(payload(5,160)))


def rounding():
    """Check the actual encoder on signed grids including even-rounding ties."""
    import numpy as np
    from fedfe.range_check.fixed31 import encode
    checks = 0
    for fine, coarse in combinations(SCALES, 2):
        # Units of 1/(4*fine) keep both encoded values and errors exact.
        ticks = np.arange(-126, 127, dtype=np.int64)
        xs = ticks / (4*fine)
        q = encode(xs, fine)
        check(np.array_equal(q, [round(int(t)/4) for t in ticks]), "tie convention")
        valid = np.abs(q) <= 31
        fine_errors = np.abs(4*q - ticks)
        old = encode(xs, coarse)
        coarse_errors = np.abs(4*(fine//coarse)*old - ticks)
        check(np.all(np.abs(old[valid]) <= 31), "nested ranges")
        check(np.all(fine_errors[valid] <= 2), "half-step bound")
        check(np.all(fine_errors[valid] <= coarse_errors[valid]), "input error increased")
        checks += int(valid.sum())
    xs = np.array([3, -1, -1, -1])/2048
    check(xs.sum() == 0 and encode(xs, 256).sum() == 0 and encode(xs, 512).sum() == 1,
          "cancellation example")
    events = rows("ablation/results/retries.csv")
    worse = 0
    for row in events:
        a, b = int(row["initial"]), int(row["final"])
        check(a in SCALES and b in SCALES and a < b, "review scales")
        check(0 <= float(row["mae_after"]) <= float(row["mae_before"]), "input MAE")
        before, after = float(row["aggregate_before"]), float(row["aggregate_after"])
        check(0 <= before <= 0.5/a and 0 <= after <= 0.5/b, "aggregate MAE bound")
        worse += int(after > before)
    check(len(events) == 504 and worse == 3, "ablation coverage")
    return dict(grid_checks=checks, ablation_retries=len(events), aggregate_mae_increases=worse)


def terminal(rule):
    try:
        rule.begin(b"round", rule.scale)
    except ValueError:
        return
    raise ValueError("terminal state reopened")


def controller():
    from fedfe.range_check.review import ScaleReview
    from fedfe.range_check.fixed31 import NO_FIT, SCALES as actual
    check(NO_FIT == 5 and actual == SCALES, "profile change")
    counts = Counter()
    for reports in product(range(1,6), repeat=5):
        candidates = tuple(i for i in USERS if reports[i-1] != 5)
        if len(candidates) < 4:
            try:
                ScaleReview(reports)
            except ValueError:
                counts["insufficient"] += 1
                continue
            raise ValueError("admitted fewer than four")
        counts["eligible"] += 1
        s0 = min(SCALES[reports[i-1]-1] for i in candidates)
        for accepted in subsets(candidates):
            rule = ScaleReview(reports)
            check(rule.begin(b"round",s0)[:2] == (1,candidates), "candidate list")
            result = rule.decide(accepted, b"first")
            best = min((SCALES[reports[i-1]-1] for i in accepted),default=0)
            expected = "abort" if len(accepted)<4 else ("retry" if best>s0 else "release")
            check(result == expected, "review decision")
            counts["first_"+result] += 1
            if result != "retry":
                terminal(rule)
                continue
            check(len(accepted)==4 and set(candidates)-set(accepted), "retry size")
            for second in subsets(accepted):
                # Simulate each alternative in a separate, fresh controller.
                other = ScaleReview(reports)
                other.begin(b"round",s0)
                check(other.decide(accepted,b"first") == "retry", "repeat decision")
                check(other.begin(b"round",best) == (2,accepted,b"first"), "retry context")
                decision = other.decide(second)
                check(decision == ("release" if second==accepted else "abort"), "second decision")
                terminal(other)
                counts["second_"+decision] += 1
    check(counts["insufficient"]+counts["eligible"] == 5**5, "reports")
    check(sum(counts["first_"+k] for k in ("abort","release","retry")) == 53248, "first grid")
    check(counts["first_retry"] == 5*sum(i**4 for i in (1,2,3)), "retry grid")
    return dict(counts)


def protocols():
    """One public coordinate, unequal weights, all post-freeze online subsets."""
    from fedfe.range_check.review import ScaleReview
    from research.pf_g1.parallel import pf_parallel as m
    keys = m.identities()
    sessions, counts = set(), Counter()
    weights = [1,2,3,4,5]
    for omitted in (None,*USERS):
        admitted = tuple(i for i in USERS if i != omitted)
        for retry in ((False,True) if omitted else (False,)):
            # Values are binary fractions. Only the omitted client's report
            # can lower the initial scale when the retry case is selected.
            updates = [v/512 for v in (-31,-7,0,11,31)]
            if retry:
                updates[omitted-1] = 48/512
            reports = tuple(2 if abs(x)*512>31 else 1 for x in updates)
            expected = sum(weights[i-1]*round(512*updates[i-1]) for i in admitted)
            for live in subsets(admitted):
                rule = ScaleReview(reports)
                for attempt in range(1,2+int(retry)):
                    scale = rule.scale
                    fx = dict(q=[[round(x*scale)] if i in rule.members else [0]
                                 for i,x in enumerate(updates,1)], scale=scale, w=weights, round=1,
                              model_hash=sha256(b"public scalar fixture").hexdigest())
                    invalid = (omitted,) if omitted and attempt==1 else ()
                    n = len(rule.members)
                    with m.pairing_guard():
                        z, info = m.run(fx, keys, review=rule, live=live, invalid=invalid)
                    check_payload(info,n,1)
                    check(info["session"] not in sessions,"session identifier reused")
                    sessions.add(info["session"])
                    check(info["admitted"]==" ".join(map(str,admitted)), "admission")
                    if attempt==1 and retry:
                        check(info["outcome"]=="retry" and info["sent"]==0 and z is None, "retry")
                        counts["retries"] += 1
                        continue
                    check(rule.state=="release" and scale==512, "final authorization")
                    check(info["mass"]==sum(weights[i-1] for i in admitted), "frozen mass")
                    if len(live)<3:
                        check(z is None and info["outcome"]=="threshold_stop" and info["sent"]==0,
                              "threshold")
                        counts["threshold_stops"] += 1
                    else:
                        check(info["outcome"]=="ok" and info["valid"]==len(live) and
                              info["key_rows"]==2 and z==(expected,), "wrong authorized sum")
                        counts["outputs"] += 1
    check(len(sessions)==272 and counts=={"outputs":66,"threshold_stops":126,"retries":80},
          "unexpected live-set coverage")
    return dict(counts, attempts=len(sessions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true",help="also run PF-G1 with public inputs")
    args = parser.parse_args()
    report = dict(archive=archive(), rounding=rounding(), controller=controller())
    if args.full:
        report["protocols"] = protocols()
    print(json.dumps(report, indent=2))
