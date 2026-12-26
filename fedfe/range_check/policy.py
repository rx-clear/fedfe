"""Choose an announced quantization profile from integer fit reports only."""
import numpy as np

# (scale S, inclusive integer limit B), narrowest decoded range first.
PROFILES=((512,8),(512,16),(512,31),(256,31),(128,31),(64,31))
NO_FIT=len(PROFILES)+1
MINIMUM=4


def first_fit(delta):
    """One-based profile index. A non-finite update has no valid profile."""
    x=float(np.max(np.abs(delta)))
    if not np.isfinite(x):
        return NO_FIT
    for j,(s,b) in enumerate(PROFILES,1):
        if np.rint(s*x)<=b:
            return j
    return NO_FIT


def select(reports,target=5):
    """Request up to target participants. Return None if fewer than four can fit."""
    if target not in (4,5):
        raise ValueError('Target must be 4 or 5')
    fit=sorted(i for i in reports if isinstance(i,(int,np.integer)) and 1<=i<=len(PROFILES))
    if len(fit)<MINIMUM:
        return None
    return fit[min(target,len(fit))-1]


def encode(delta,scale):
    raw=np.rint(np.asarray(delta)*scale)
    if not np.isfinite(raw).all() or np.max(np.abs(raw))>=2**63:
        raise ValueError('Cannot encode a non-finite or unrepresentable update')
    return raw.astype(np.int64)
