"""Enumerate the local scale-review gate, not a cryptographic verification game.
Each path consists of a report vector followed by all permitted ordered subsets
of verifying identities at each reached attempt. No-fit is report code 5.
Run: python -m experiments.blocksys.check_gate
"""
from collections import Counter
from itertools import product,combinations
from math import comb
from pathlib import Path
import argparse, json
from fedfe.range_check.review import ScaleReview
from fedfe.paths import RESULTS

def subsets(ids):
    for k in range(len(ids)+1):
        yield from combinations(ids,k)

def refused(f,*args,**kwargs):
    try: f(*args,**kwargs)
    except ValueError: return
    raise AssertionError("A closed or mismatched transition was accepted")

def stop(g,answer):
    assert g.state==answer and answer in ("release","abort")
    refused(g.begin,"round-A",g.scale)
    refused(g.decide,g.members)
    assert g.state==answer

def enumerate_gate(n):
    # The oracle uses the literal numeric minimum, independent of scale_for.
    val={1:512,2:256,3:128,4:64}
    c=Counter()
    for reports in product((1,2,3,4,5),repeat=n):
        c["report_vectors"]+=1
        members=tuple(i+1 for i,a in enumerate(reports) if a in val)
        if len(members)<4:
            refused(ScaleReview,reports,roster_size=n)
            c["insufficient_reports"]+=1
            continue
        initial=min(val[reports[i-1]] for i in members)
        for accepted in subsets(members):
            c["first_decisions"]+=1
            g=ScaleReview(reports,roster_size=n)
            assert g.begin("round-A",initial)==(1,members,b"")
            result=g.decide(accepted,b"first")
            if len(accepted)<4:
                stop(g,"abort")
                assert result=="abort"
                c["first_abort"]+=1
                continue
            best=min(val[reports[i-1]] for i in accepted)
            assert g.scale==best and g.members==accepted
            if initial==best:
                assert result=="release" and g.attempt==1
                stop(g,"release")
                c["direct_authorizations"]+=1
                continue
            assert initial<best and result=="retry" and g.state=="retry"
            c["retries"]+=1
            refused(g.begin,"round-B",best)
            refused(g.begin,"round-A",initial)
            for again in subsets(accepted):
                c["second_decisions"]+=1
                # Rebuild the prefix so every complete path has its own gate.
                h=ScaleReview(reports,roster_size=n)
                h.begin("round-A",initial)
                assert h.decide(accepted,b"first")=="retry"
                assert h.begin("round-A",best)==(2,accepted,b"first")
                expected="release" if again==accepted else "abort"
                assert h.decide(again,b"second")==expected
                stop(h,expected)
                if again==accepted:
                    assert (h.members,h.scale)==(accepted,best)
                    c["retry_authorizations"]+=1
                else:
                    c["retry_abort"]+=1
                    if len(again)>=4: c["changed_roster_still_at_least_four"]+=1
    # Independent combinatorial checks. For m feasible reporters and k successes,
    # a retry requires the scale-limiting report to lie outside the k successes.
    expected_retries=0
    expected_second=0
    for m in range(4,n+1):
        for k in range(4,m):
            t=comb(n,m)*comb(m,k)*sum((a**k-(a-1)**k)*(4**(m-k)-a**(m-k)) for a in range(1,5))
            expected_retries+=t
            expected_second+=t*(2**k)
    assert c["report_vectors"]==5**n
    assert c["first_decisions"]==sum(comb(n,m)*8**m for m in range(4,n+1))
    assert c["retries"]==c["retry_authorizations"]==expected_retries
    assert c["second_decisions"]==expected_second
    c["terminal_paths"]=c["insufficient_reports"]+c["first_decisions"]-c["retries"]+c["second_decisions"]
    c["authorized"]=c["direct_authorizations"]+c["retry_authorizations"]
    c["stopped"]=c["insufficient_reports"]+c["first_abort"]+c["retry_abort"]
    assert c["authorized"]==sum(comb(n,k)*4**k*5**(n-k) for k in range(4,n+1))
    assert c["authorized"]+c["stopped"]==c["terminal_paths"]
    c["changed_roster_still_at_least_four"]+=0
    c["mismatches"]=0
    return dict(c)

def main():
    if not __debug__: raise RuntimeError("Do not run with -O.")
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    opt=p.parse_args()
    out={str(n):enumerate_gate(n) for n in (5,6)}
    print(json.dumps(out,indent=2))
    if opt.out:
        if opt.out.resolve().is_relative_to(RESULTS.resolve()):
            p.error("Choose an output outside results/")
        with opt.out.open("x",encoding="utf8") as f:
            f.write(json.dumps(out,indent=2)+"\n")
    else:
        assert out==json.loads((RESULTS/"blocksys"/"gate.json").read_text())
        print("Both rosters match the archived results.")
if __name__=="__main__": main()
