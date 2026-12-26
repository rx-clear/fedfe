"""Check profile selection, rounding and all subsets of valid preflight reports."""
from pathlib import Path
import sys,json,itertools
from fedfe.range_check.policy import PROFILES,NO_FIT,select,first_fit,encode,MINIMUM
import pandas as pd
import numpy as np
from scipy.stats import t

def check(ok,msg):
    if not ok: raise ValueError(msg)

def test_policy():
    n=0
    for reports in itertools.product(range(1,NO_FIT+1),repeat=5):
        count=sum(m<NO_FIT for m in reports)
        for k in [4,5]:
            j=select(reports,k)
            if count<MINIMUM:
                check(j is None,'Insufficient reports')
            else:
                expected=next(l for l in range(1,NO_FIT) if sum(m<=l for m in reports)>=min(k,count))
                check(j==expected,'Profile order')
            n+=1
    # Include round-to-even ties and both signs at every profile boundary.
    xs=set(np.linspace(0,.45,451))
    for s,b in PROFILES:
        x=(b+.5)/s
        xs.update([np.nextafter(x,0),x,np.nextafter(x,1)])
    for x in xs:
        delta=np.array([-x,x])
        flags=[bool(np.all(np.abs(encode(delta,s))<=b)) for s,b in PROFILES]
        check(flags==sorted(flags),'Non-monotone profiles')
        check(first_fit(delta)==(flags.index(True)+1 if True in flags else NO_FIT),'Boundary')
    return n
