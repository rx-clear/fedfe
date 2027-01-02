"""Five-client public-data experiment. No inference of training honesty from range validity."""

import time
from hashlib import sha256

import numpy as np

from fedfe.range_check import fixed31
from fedfe.range_check.review import ScaleReview

from .components import COMPONENTS, forward
from .gaussian import COMBINED, GAUSSIAN, disturb

ALL = (1, 2, 3, 4, 5)

QUANT = (*COMPONENTS, "unchecked", "fixed128", "initial", "review", "pf-g1")
FAULT = ("invalid_proof", "bad_share", "bad_reply", "dropout", "bad_key")
CASES = ("clean", "overflow_1", "overflow_2", "overflow_coarse", "within_flip", "label_shift", *FAULT)


def ids(s):
    return " ".join(str(i) for i in s)


def aggregate(delta, w, mode, case, target, step, head, signers=None, *, seed=0):
    """Compute an independent reference first. In pf-g1 mode only the decoded Z updates the model."""
    if step == 1:
        case = "clean"
    delta = np.asarray(delta, dtype=np.float64)
    w = np.asarray(w, dtype=np.int64)
    if mode not in QUANT or target not in ALL or case not in (*CASES, *GAUSSIAN):
        raise ValueError("protocol configuration")
    if case in (*FAULT, *COMBINED) and mode != "pf-g1":
        raise ValueError("requires real PF-G1")
    info = {
        "committed": 0,
        "attempts": 0,
        "admitted": "",
        "valid_replies": None,
        "key_rows": None,
        "weight": 0,
        "rejected": "",
        "invalid": "",
        "verify_ms": None,
        "proof_ms": None,
        "crypto_ms": None,
        "crypto_payload_B": None,
        "response_sent": None,
        "wrong_accept": 0,
        "wrong_reject": 0,
        "valid_submissions": 0,
        "invalid_submissions": 0,
    }

    def stop(status):
        info["status"] = status
        return None, info

    # Controlled stress: a large but encodable first value sets a coarse starting scale.
    # The same participant then fails the check. Keep the normal scenario untouched.
    if case == "overflow_coarse":
        delta = delta.copy()
        delta[target - 1, 0] = 0.2
    original = delta
    delta, attack = disturb(delta, case, seed, step, target)
    info.update(attack)
    gaussian_case = case in GAUSSIAN
    if case in COMBINED:
        case = COMBINED[case]
    # Main comparison replaces the upload AFTER an otherwise honest fit report.
    report_input = delta if case == "gauss_fit" else original
    reports = [fixed31.first_fit(x) for x in report_input]
    if fixed31.NO_FIT in reports:
        return stop("preflight_no_fit")
    scale = 128 if mode == "fixed128" else fixed31.SCALES[max(reports) - 1]
    info["first_scale"] = scale
    q = fixed31.encode(delta, scale)
    bad = ()
    if case.startswith("overflow") or case in ("bad_share", "invalid_proof"):
        bad = (target,)
        if case == "overflow_2":
            bad = tuple(sorted((target, max(set(ALL) - {target}))))
    # Real invalid proofs use the repository fixture, never a purported valid proof for 32.
    submitted = q.copy()
    if case.startswith("overflow"):
        submitted[np.array(bad) - 1, 0] = 32
    if mode == "fixed128" and (abs(q) > 31).any():
        bad = tuple(sorted(set(bad) | set((np.flatnonzero((abs(q) > 31).any(1)) + 1).tolist())))
    outside = ()
    if gaussian_case:
        outside = tuple(int(j) + 1 for j in np.flatnonzero((abs(q) > 31).any(1)))
        bad = tuple(sorted(set(bad) | set(outside)))
        rows_attacked = [int(i) - 1 for i in attack["attacked"].split()]
        info.update(
            outside=ids(outside),
            attack_max_q=int(np.abs(q[rows_attacked]).max()),
            out_coordinates=int((np.abs(q[rows_attacked]) > 31).sum()),
            proxy_submissions=len(outside) if mode == "pf-g1" else 0,
        )
        if case == "gauss_add":
            info["pre_noise"] = original[target - 1].tolist()
    t0 = time.perf_counter()
    eligible = tuple(i for i in ALL if i not in bad)
    admitted = (
        ALL
        if mode == "unchecked"
        else tuple(
            i
            for i in ALL
            if np.max(np.abs(submitted[i - 1])) <= 31
            and not (case in ("bad_share", "invalid_proof") and i == target)
        )
    )
    info.update(
        invalid=ids(bad),
        admitted=ids(admitted),
        rejected=ids(i for i in ALL if i not in admitted),
        invalid_submissions=len(bad),
        valid_submissions=5 - len(bad),
        wrong_accept=len(set(admitted) - set(eligible)),
        wrong_reject=len(set(eligible) - set(admitted)),
        attempts=1,
        range_ms=1000 * (time.perf_counter() - t0) if mode != "unchecked" else None,
    )
    if len(admitted) >= 4 and mode in ("review", "pf-g1"):
        scale = fixed31.SCALES[max(reports[i - 1] for i in eligible) - 1]
        if scale > info["first_scale"]:
            submitted = fixed31.encode(delta, scale)
            info["attempts"] = 2
            if gaussian_case and (np.abs(submitted[np.array(admitted) - 1]) > 31).any():
                # A non-encodable repeat is never used as a valid output.
                raise ValueError("Second Gaussian submission does not fit the improved scale")
    info["scale"] = scale
    use = np.asarray(admitted, dtype=int) - 1
    mass = int(sum(w[use]))
    ref = w[use] @ submitted[use]
    z = ref
    if mode in COMPONENTS:
        if case not in ("clean", "gauss_bound"):
            raise ValueError("Only complete, honest rosters")
        z, details = forward(mode, q, w, head, step, scale)
        info.update(details)
    if mode == "pf-g1":
        from research.pf_g1.serial import pf_g1

        if signers is None:
            raise ValueError("missing signers")
        rule = ScaleReview(reports)
        live = tuple(i for i in ALL if not (case == "dropout" and i == target))
        evidence = []
        for attempt in range(1, 3):
            rows = fixed31.encode(delta, rule.scale)
            if attempt == 1 and outside:
                # The honest prover cannot encode an out-of-range witness. Exercise its
                # invalid-proof fixture on a zero placeholder and count each proxy explicitly.
                rows[np.array(outside) - 1] = 0
            fx = {
                "q": [rows[i - 1].tolist() if i in rule.members else [0] * delta.shape[1] for i in ALL],
                "w": w.tolist(),
                "round": step,
                "model_hash": sha256(np.asarray(head, dtype=">f8").tobytes()).hexdigest(),
                "scale": rule.scale,
            }
            try:
                with pf_g1.pairing_guard():
                    out, r = pf_g1.run(
                        fx,
                        signers,
                        review=rule,
                        live=live,
                        invalid=bad if attempt == 1 and case != "bad_share" else (),
                        bad_share=bad if case == "bad_share" and attempt == 1 else (),
                        bad_response=(target,) if case == "bad_reply" else (),
                        corrupt_key=case == "bad_key",
                    )
            except ValueError as exc:
                if case != "bad_key" or str(exc) != "aggregate key mismatch":
                    raise
                info["key_failed"] = 1
                return stop("key_rejected")
            if r["admitted"] != ids(eligible):
                raise RuntimeError("Unexpected actual admission")
            evidence.append(r)
            if r["outcome"] != "retry":
                break
            if r["sent"] or out is not None:
                raise RuntimeError("Premature release")
        if len(evidence) != info["attempts"] or fx["scale"] != scale:
            raise RuntimeError("Retry mismatch")
        info.update(
            verify_ms=sum(t["verify_ms"] for t in evidence),
            proof_ms=sum(t["prove_ms"] for t in evidence),
            crypto_ms=sum(t["wall_ms"] for t in evidence),
            crypto_payload_B=sum(t["vector_B"] + t["proof_B"] + t["sealed_B"] for t in evidence),
            response_sent=r["sent"],
            valid_replies=r["valid"],
            key_rows=r["key_rows"],
            sessions=ids(t["session"] for t in evidence),
        )
        if len(eligible) < 4:
            if out is not None or r["outcome"] != "abort" or r["sent"]:
                raise RuntimeError("Expected abort")
        else:
            expected_count = len(eligible) - int(case in ("bad_reply", "dropout"))
            if case == "bad_key" or not (
                r["outcome"] == "ok"
                and r["key_rows"] == 2
                and r["valid"] == expected_count
                and r["mass"] == mass
                and np.array_equal(out, ref)
            ):
                raise RuntimeError("PF-G1 mismatch")
            z = np.asarray(out)
    if len(admitted) < 4:
        return stop("insufficient_contributors")
    update = z / (mass * scale)
    info.update(
        committed=1,
        status="ok",
        weight=mass,
        z_digest=sha256(z.astype(">i8").tobytes()).hexdigest(),
        mae=float(abs(update - np.average(delta[use], axis=0, weights=w[use])).mean()),
    )
    return update, info
