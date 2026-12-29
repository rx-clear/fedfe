"""Check profile selection, rounding and all subsets of valid preflight reports."""
import itertools

import numpy as np

from fedfe.range_check.policy import MINIMUM, PROFILES as ARCHIVED_PROFILES, encode, first_fit, select
from fedfe.range_check.fixed31 import POLICY_ID, PROFILES


def check(ok,msg):
    if not ok: raise ValueError(msg)


def profiles_for_config(cfg):
    """Never reinterpret a historical profile number under the four-scale rule."""
    table = cfg.get("profiles_scale_limit")
    if "range_policy" in cfg:
        check(cfg["range_policy"] == POLICY_ID, "Unknown range policy")
        check(table == [list(p) for p in PROFILES], "Expected the four fixed-31 scales")
        return PROFILES
    check(table == [list(p) for p in ARCHIVED_PROFILES], "Missing or inconsistent range policy")
    return ARCHIVED_PROFILES


def test_policy(profiles=ARCHIVED_PROFILES):
    no_fit = len(profiles) + 1
    n=0
    for reports in itertools.product(range(1,no_fit+1),repeat=5):
        count=sum(m<no_fit for m in reports)
        for k in [4,5]:
            j=select(reports,k,profiles=profiles)
            if count<MINIMUM:
                check(j is None,'Insufficient reports')
            else:
                expected=next(l for l in range(1,no_fit) if sum(m<=l for m in reports)>=min(k,count))
                check(j==expected,'Profile order')
            n+=1
    # Include round-to-even ties and both signs at every profile boundary.
    xs=set(np.linspace(0,.45,451))
    for s,b in profiles:
        x=(b+.5)/s
        xs.update([np.nextafter(x,0),x,np.nextafter(x,1)])
    for x in xs:
        delta=np.array([-x,x])
        flags=[bool(np.all(np.abs(encode(delta,s))<=b)) for s,b in profiles]
        check(flags==sorted(flags),'Non-monotone profiles')
        check(first_fit(delta,profiles=profiles)==(flags.index(True)+1 if True in flags else no_fit),'Boundary')
    return n
