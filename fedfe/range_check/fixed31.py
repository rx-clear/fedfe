"""BlockSys profile numbers 1..4, plus 5 for an update that cannot fit.

Keep these reports distinct from the six-profile training records. All
rounding, acceptance and aggregation use the same functions as main.
"""
from functools import partial

from . import policy
from .policy import LIMIT, MINIMUM, SCALES, apply_personal, encode

POLICY_ID = "fixed31-v1"
PROFILES = tuple((scale, LIMIT) for scale in SCALES)
NO_FIT = len(PROFILES) + 1
first_fit = partial(policy.first_fit, profiles=PROFILES)
select = partial(policy.select, profiles=PROFILES)
encode_round = partial(policy.encode_round, profiles=PROFILES)
