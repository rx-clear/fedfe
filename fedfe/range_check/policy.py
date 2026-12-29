"""Per-round integer encoding. Only the explicit legacy mode clips coordinates."""
from dataclasses import dataclass
import numpy as np

# (scale S, inclusive integer limit B), narrowest decoded range first.
PROFILES = ((512, 8), (512, 16), (512, 31), (256, 31), (128, 31), (64, 31))
NO_FIT = len(PROFILES) + 1
MINIMUM = 4
DEFAULT_SCALE = 512
LIMIT = 31
MODES = ("dynamic", "fixed", "legacy")
SCALES = tuple(dict.fromkeys(s for s, _ in PROFILES))


def first_fit(delta, *, profiles=PROFILES):
    """One-based profile index. A non-finite update has no valid profile."""
    x = float(np.max(np.abs(np.asarray(delta, dtype=np.float64))))
    if not np.isfinite(x):
        return len(profiles) + 1
    for j, (s, b) in enumerate(profiles, 1):
        if np.rint(s * x) <= b:
            return j
    return len(profiles) + 1


def select(reports, target=5, *, profiles=PROFILES):
    """Request up to target participants. Return None if fewer than four can fit."""
    if not isinstance(target, (int, np.integer)) or target not in (4, 5, 10, 20):
        raise ValueError("Target must be 4, 5, 10 or 20")
    fit = sorted(i for i in reports if isinstance(i, (int, np.integer))
                 and not isinstance(i, (bool, np.bool_)) and 1 <= i <= len(profiles))
    if len(fit) < MINIMUM:
        return None
    return fit[min(target, len(fit)) - 1]


def encode(delta, scale):
    """Round to nearest even. Keep out-of-range integers for receiver checks."""
    if not isinstance(scale, (int, np.integer)) or isinstance(scale, (bool, np.bool_)) or scale <= 0:
        raise ValueError("Scale must be a positive integer")
    with np.errstate(over="ignore", invalid="ignore"):
        raw = np.rint(np.asarray(delta, dtype=np.float64) * scale)
    if not raw.size or not np.isfinite(raw).all() or np.max(np.abs(raw)) >= 2**63:
        raise ValueError("Cannot encode an empty, non-finite or unrepresentable update")
    return raw.astype(np.int64)


@dataclass(frozen=True)
class EncodedRound:
    values: np.ndarray
    scale: int
    limit: int
    profile: int | None
    reports: tuple[int, ...]
    mode: str
    raw_peak: int
    clipped: int

    def accepted(self):
        """Always check the actual submitted values, independently of fit reports."""
        return np.all((self.values >= -self.limit) & (self.values <= self.limit), axis=1)

    def diagnostics(self):
        return dict(quantization=self.mode, scale=self.scale, limit=self.limit,
                    max_abs_before_clip=self.raw_peak, clipped_coordinates=self.clipped)


def encode_round(delta, *, mode="dynamic", target=5, scale=None, limit=None, proof=False,
                 profiles=PROFILES):
    """Encode a client-by-coordinate matrix without modifying the input.

    The current proof backend validates [-31, 31]. For it the first three
    profiles share a scale and use the same proved limit. Its bound is fixed.
    """
    matrix = np.asarray(delta)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected finite, non-empty client-by-coordinate updates")
    if mode not in MODES:
        raise ValueError("Unknown quantization mode")
    if mode != "fixed" and (scale is not None or limit is not None):
        raise ValueError("Only fixed mode takes a scale or limit")
    profile = None
    reports = ()
    if mode == "dynamic":
        reports = tuple(first_fit(row, profiles=profiles) for row in matrix)
        profile = select(reports, target, profiles=profiles)
        if profile is None:
            raise ValueError("Fewer than four clients can fit a valid profile")
        if proof:
            profile = max(profile, profiles.index((DEFAULT_SCALE, LIMIT)) + 1)
        scale, limit = profiles[profile - 1]
    else:
        scale = DEFAULT_SCALE if scale is None else scale
        limit = LIMIT if limit is None else limit
        if scale not in SCALES:
            raise ValueError(f"Fixed scale must be one of {SCALES}")
        if type(limit) is not int or not 1 <= limit <= LIMIT:
            raise ValueError("Fixed limit must be an integer in [1, 31]")
    if proof and limit != LIMIT:
        raise ValueError("The encrypted backend requires limit 31")
    q = encode(matrix, scale)
    peak = int(np.max(np.abs(q)))
    clipped = 0
    if mode == "legacy":
        clipped = int(np.count_nonzero(np.abs(q) > limit))
        q = np.clip(q, -limit, limit)
    return EncodedRound(q, scale, limit, profile, reports, mode, peak, clipped)


def apply_personal(head, private, candidates, weights, batch):
    """Commit a checked shared head and only the included private states."""
    valid = batch.accepted()
    if len(valid) != len(private) or len(valid) != len(candidates) or len(valid) != len(weights):
        raise ValueError("Client counts differ")
    if valid.sum() < MINIMUM:
        return head, private, valid
    active = np.asarray(weights)[valid]
    if active.ndim != 1 or not np.isfinite(active).all() or not np.all(active > 0):
        raise ValueError("Expected positive sample weights")
    update = (active @ batch.values[valid]) / (active.sum() * batch.scale)
    next_head = head + update.reshape(head.shape)
    next_private = [new if ok else old for old, new, ok in zip(private, candidates, valid, strict=True)]
    return next_head, next_private, valid
