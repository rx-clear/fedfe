"""Use the existing four BlockSys second-step fixtures and the ScaleReview state machine."""
import sys
from pathlib import Path
from study_g1 import write, fingerprint
from pf_g1 import require, identities, pairing_guard, run
from experiments.review_crypto import FIXTURES
from fedfe.core.backend import init, model
from fedfe.range_check import fixed31
from fedfe.range_check.review import ScaleReview


def scenario(name):
    ds, seed, fail_retry = FIXTURES[name]
    sites, head, private, w = init(ds, "non_iid", seed)
    updates, temp = model.local_updates(sites, head, private)
    head, private, valid = fixed31.apply_personal(head, private, temp, w, fixed31.encode_round(updates))
    require(valid.all(), "warm up")
    delta, _ = model.local_updates(sites, head, private)
    delta.setflags(write=False)
    review = ScaleReview(fixed31.encode_round(delta, proof=True).reports)
    signers = identities()
    rows = []
    for no in (1, 2):
        members, scale = review.members, review.scale
        # Keep the global indexing, only listed members participate.
        rows_q = [fixed31.encode(delta[i-1], scale).tolist() if i in members else [0]*head.size
                  for i in range(1, 6)]
        fx = dict(q=rows_q, w=w.tolist(), model_hash=fingerprint(head), round=2, scale=int(scale))
        bad = (5,) if no==1 else ((4,) if fail_retry else ())
        with pairing_guard():
            value, r = run(fx, signers, invalid=bad, review=review)
        require(r["admitted"]==" ".join(str(i) for i in members if i not in bad), "admission")
        if review.state=="release":
            gold = fixed31.encode_round(delta[:4], proof=True)
            truth = tuple(map(int,w[:4] @ gold.values))
            require(value==truth and scale==gold.scale and r["mass"]==sum(w[:4]), "output mismatch")
            require(r["sent"]==4 and r["key_rows"]==2 and not fail_retry, "release")
        else:
            require(value is None and r["sent"]==r["key_rows"]==0, "premature release")
        rows.append(dict(fixture=name, dataset=ds, seed=seed, attempt=no, scale=scale,
                         roster=" ".join(map(str,members)), action=review.state,
                         checked_coordinates=len(value) if value is not None else 0, **r))
        if review.state!="retry":
            break
    require(review.state==("abort" if fail_retry else "release"), "unexpected terminal state")
    require(len(rows)==(1 if name=="vessel" else 2), "attempt count")
    require(len({row["session"] for row in rows})==len(rows), "session reuse")
    return rows


if __name__=="__main__":
    path = Path(sys.argv[1])
    require(not path.exists(), "use a new location")
    results = [row for name in FIXTURES for row in scenario(name)]
    write(path, results)
    print("PASS", [(r["fixture"], r["scale"], r["action"]) for r in results])
