"""Sum authenticated G1 ciphertext vectors for the already-frozen FedFE roster."""
from time import perf_counter_ns


BACKENDS = ("py_ecc", "pyblst")
STAGES = ("ct_validation_ms", "ct_weighting_ms", "ct_sum_ms", "pairing_ms", "remaining_open_ms")


def select(name, proof):
    if name == "py_ecc":
        return None
    if name != "pyblst" or proof.__name__ != "fedfe.crypto.block_proof":
        raise ValueError("Native ciphertext aggregation requires the bundled backend")
    from fedfe.crypto.native_proof import NativeGroup
    return NativeGroup


def weighted_sum(uploads, weights, dim, backend, protocol, proof):
    """Check all encodings before use. Return weighted points in the usual py_ecc format."""
    start = perf_counter_ns()
    group = select(backend, proof)
    if not uploads or uploads.keys() != weights.keys() or type(dim) is not int or dim <= 0:
        raise ValueError("Invalid roster or dimension")
    if any(type(w) is not int or w <= 0 for w in weights.values()):
        raise ValueError("Invalid weight")
    if any(type(buf) is not bytes or len(buf) != 48*dim for buf in uploads.values()):
        raise ValueError("Invalid ciphertext vector length")
    decoded = []
    for i, buf in uploads.items():
        reader = proof.Reader(buf) if group is None else proof.Reader(buf, group)
        decoded.append((weights[i], [reader.point() for _ in range(dim)]))
    checked = perf_counter_ns()
    if group is None:
        points = tuple(protocol.gsum(protocol.mul(v[k], w) for w, v in decoded) for k in range(dim))
    else:
        from py_ecc.bls.point_compression import decompress_G1

        def combine(k):
            weight, values = decoded[0]
            total = group.mul(values[k], weight)
            for w, v in decoded[1:]:
                total = group.add(total, group.mul(v[k], w))
            # Only the sum of locally validated subgroup points crosses this boundary.
            return decompress_G1(int.from_bytes(group.pt(total), "big"))

        points = tuple(combine(k) for k in range(dim))
    done = perf_counter_ns()
    return points, dict(ct_validation_ms=(checked-start)/1e6, ct_weighting_ms=(done-checked)/1e6,
                        ct_sum_ms=(done-start)/1e6)


def check_workers(workers, protocol):
    if type(workers) is not int or not 1 <= workers <= 5:
        raise ValueError("Pairing workers must be in [1, 5]")
    if workers > 1 and protocol.__name__ != "fedfe.crypto.protocol":
        raise ValueError("Parallel pairing requires the bundled backend")


def pair_authorized_sum(points, bases, key, workers, protocol):
    """Server-only calls to the existing pairing routine after both key checks.

    Spawn a dedicated pool per authorized round. Workers receive the verified aggregate
    key, public bases and weighted sums only, never individual uploads or signing keys.
    """
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat
    from multiprocessing import get_context

    check_workers(workers, protocol)
    if not points or len(points) != len(bases):
        raise ValueError("Missing aggregate points or bases")
    if workers == 1:
        return tuple(protocol.pairing_diff(point, base, key) for point, base in zip(points, bases, strict=True))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        chunksize = max(1, len(points) // (workers*4))
        values = tuple(pool.map(protocol.pairing_diff, points, bases, repeat(key), chunksize=chunksize))
    if len(values) != len(points):
        raise RuntimeError("Incomplete pairing results")
    return values
