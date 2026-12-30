"""Single-process correctness study over PUBLIC research data. Do not deploy.
Requires rx-clear/fedfe at 3250ed894d1f2f63a3d108b2fe369909cbc133f0.
One frozen weighted sum per independent session, not a general FE API.
"""
from secrets import token_bytes, randbelow
from time import perf_counter, process_time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
import pyblst
import py_ecc.optimized_bls12_381 as curve
from fedfe.crypto import block_proof as bp, protocol as p
from fedfe.crypto.native_proof import NativeGroup as g, NativePublic

P, T, USERS = bp.P, 3, (1, 2, 3, 4, 5)
D = b"PF-FedFE-G1/research/1"
H = bp.h


def require(condition, label):
    if not condition:
        raise ValueError(label)


@contextmanager
def pairing_guard():
    """Fail fast on the pairing APIs used by the repository. Not a binary audit."""
    def forbidden(*args, **kwargs):
        raise AssertionError("Pairing path reached")
    with ExitStack() as stack:
        for mod, names in ((p, ("pairing", "pairing_diff", "final_exponentiate")),
                           (curve, ("pairing", "final_exponentiate")),
                           (pyblst, ("miller_loop", "final_verify"))):
            for name in names:
                stack.enter_context(patch.object(mod, name, forbidden))
        yield


def identities():
    return {i: Ed25519PrivateKey.generate() for i in USERS}


def scaled(points, weights):
    out = pyblst.BlstP1Element()
    for x, w in zip(points, weights, strict=True):
        out = out + g.mul(x, w)
    return out


def commit(A, vector):
    return tuple(g.dot(row, vector) for row in A)


def accepts_share(A, coeffs, j, v):
    if len(v) != 2 or j not in USERS or len(coeffs) != T:
        return False
    if any(type(x) is not int or not 0 <= x < P for x in v):
        return False
    return commit(A, v) == tuple(scaled(col, (1, j, j*j)) for col in zip(*coeffs, strict=True))


def check_key(A, K, key):
    require(len(key) == 2 and all(type(x) is int and 0 <= x < P for x in key)
            and commit(A, key) == K, "aggregate key mismatch")


def pack(v):
    require(len(v) == 2 and all(type(x) is int and 0 <= x < P for x in v), "field encoding")
    return b"".join(map(bp.scalar, v))


def unpack(buf):
    require(len(buf) == 64, "field length")
    v = tuple(int.from_bytes(buf[k:k+32], "big") for k in (0, 32))
    require(pack(v) == buf, "field canonical")
    return v


class OutputEncoding:
    """Adapt G1 to the existing FedFE decoder's group interface for authorized sums."""
    def __init__(self, value):
        self.value = value

    @property
    def coeffs(self):
        return (self.value.compress(),)

    def __pow__(self, n):
        return OutputEncoding(g.mul(self.value, n))

    def __mul__(self, other):
        return OutputEncoding(self.value + other.value)

    def __eq__(self, other):
        return self.value == other.value


class LocalGate:
    """Simulation of one holder's in-memory approval. No persistent anti-rollback."""
    def __init__(self, frozen):
        self.frozen = frozen
        self.used = False

    def take(self, requested):
        require(not self.used and requested == self.frozen, "unauthorized/repeated release")
        self.used = True


def _wire_error(v):
    return ((v[0] + 1) % P, v[1])


def run(fx, signers, *, live=USERS, invalid=(), bad_share=(), bad_response=(),
        delay=False, corrupt_key=False, bad_delayed=False, review=None, workers=None, schedule="serial", trace=None):
    """Simulate all roles on one host. Input faults are test fixtures, never decisions.
    'live' is the post-freeze connected set; only accepted members may respond.
    """
    q, w, step, scale = fx["q"], fx["w"], fx["round"], fx["scale"]
    d = len(q[0])
    require(d in (1, 16, 160) and len(q) == len(w) == 5 and all(len(r) == d for r in q), "shape")
    require(all(type(x) is int and 0 < x < 2**31 for x in w)
            and 31 * sum(w) < 2**31, "weights")
    require(type(step) is int and step > 0 and scale in (64,128,256,512)
            and fx.get("limit", 31) == 31, "context")
    for ids in (live, invalid, bad_share, bad_response):
        require(all(type(i) is int and i in USERS for i in ids) and len(ids) == len(set(ids)), "roster")
    model = bytes.fromhex(fx["model_hash"])
    require(len(model) == 32 and p.T == T, "context")
    pk = {i: signers[i].public_key() for i in USERS}
    directory = tuple((i, pk[i].public_bytes_raw()) for i in USERS)
    require(len(set(k for i,k in directory)) == len(USERS), "duplicate identities")
    system = H(D, "system", directory, T, 4, d, 31, 32)
    weights = dict(enumerate(w, 1))
    if schedule not in ("serial", "server", "clients", "both"):
        raise ValueError("unrecognized schedule")
    if schedule != "serial":
        require(workers is not None and workers.active, "no workers")
    prev_cpu = workers.busy_s if workers is not None else 0
    start, cpu = perf_counter(), process_time()
    aid = H(D, "attempt", system, model, step, scale, w, token_bytes(32))
    members = USERS
    if review is not None:
        reports = list(map(int, review.reports))
        context = H(D, "review", system, model, step, w, reports)
        attempt, members, previous = review.begin(context, scale)
        require(set(members) <= set(USERS) and len(members) >= 4 and set(invalid) <= set(members), "review roster")
        aid = H(D, "fresh-attempt", context, attempt, members, previous, aid)
    # Fresh authenticated ephemeral keys under pinned simulation identities.
    eph = {i: X25519PrivateKey.generate() for i in members}
    ek = {i: e.public_key() for i, e in eph.items()}
    roster = [(i, ek[i].public_bytes_raw()) for i in members]
    require(len(set(k for i,k in roster)) == len(members), "duplicate ephemeral key")
    config = H(D, "config", aid, roster)
    for i in members:
        pk[i].verify(signers[i].sign(config), config)
    A = tuple(tuple(g.base(D, config, "A", b, h) for h in range(2)) for b in range(2))
    J = g.base(D, "range")
    # Two independent degree-2 polynomials per client. The constant
    # commitments double as the registered keys used in the range statement.
    secrets = {i: tuple((randbelow(P), randbelow(P)) for _ in range(T)) for i in members}
    commits = {i: tuple(commit(A, v) for v in secrets[i]) for i in members}
    reg = H(D, "registration", config, [(i, [[g.pt(x) for x in row] for row in commits[i]])
                                         for i in members])
    pending = None
    if delay:
        require(len(live) >= T, "repair plan")
        pending = (next(i for i in members if i != live[0]), live[0])
    packets, local = {}, {}
    require(not bad_delayed or delay, "no delayed share")
    for i in members:
        for j in members:
            v = p.evaluate(secrets[i], j)
            if i == j:
                local[i, j] = v
                continue
            if i in bad_share or (bad_delayed and pending == (i, j)):
                v = _wire_error(v)
            aad = H(D, "packet", reg, i, j)
            nonce = token_bytes(12)
            channel = ChaCha20Poly1305(p.sealkey(eph[i], ek[j], aad, config))
            packets[i, j] = nonce + channel.encrypt(nonce, pack(v), aad)
    manifests = {}
    for i in members:
        body = H(D, "manifest", reg, i, [(j, H(packets[i,j])) for j in members if i != j])
        sig = signers[i].sign(body)
        pk[i].verify(sig, body)
        manifests[i] = H(body, sig)
    gamma = H(D, "ready", reg, list(manifests.items()))
    pub = {i: NativePublic("joint", d, 32, system, aid, gamma, i, A, commits[i][0], J) for i in members}

    def deliver(i, j):
        packet = packets[i,j]
        aad = H(D, "packet", reg, i, j)
        channel = ChaCha20Poly1305(p.sealkey(eph[j], ek[i], aad, config))
        local[i,j] = unpack(channel.decrypt(packet[:12], packet[12:], aad))

    for i, j in packets:
        if pending != (i,j):
            deliver(i, j)
    share_valid = {i: all(accepts_share(A, commits[i], j, local[i,j]) for j in members
                          if (i,j) != pending) for i in members}
    generated = {}
    t0 = perf_counter()
    parallel_proofs = (workers.prove(members, pub, secrets, q)
                       if schedule in ("clients", "both") else None)
    for i in members:
        ct, proof = (parallel_proofs[i] if parallel_proofs is not None
                     else bp.prove(pub[i], secrets[i][0], q[i-1]))
        if i in invalid:
            proof = proof[:-1] + bytes([proof[-1] ^ 1])
        msg = H(D, "upload", gamma, i, ct, proof)
        generated[i] = (ct, proof, signers[i].sign(msg))
    t1 = perf_counter()
    accepted, leaves = [], []
    verdicts = {}
    if schedule in ("server", "both"):
        for i in members:
            ct, proof, sig = generated[i]
            pk[i].verify(sig, H(D, "upload", gamma, i, ct, proof))
        verdicts = workers.verify(members, pub, generated)
    for i in members:
        ct, proof, sig = generated[i]
        msg = H(D, "upload", gamma, i, ct, proof)
        if schedule in ("serial", "clients"):
            pk[i].verify(sig, msg)
            verdicts[i] = bp.verify(pub[i], ct, proof)
        if verdicts[i] and share_valid[i]:
            accepted.append(i)
            leaves.append(H(msg, sig))
    t2 = perf_counter()
    if trace is not None:
        # Public test transcripts for differential testing, never written to disk.
        trace.update(pub=pub, generated=generated, verdicts=verdicts)
    S = tuple(accepted)
    R = tuple(j for j in S if j in live)
    W = sum(weights[i] for i in S)
    stats = dict(session=aid.hex(), admitted=" ".join(map(str, S)), mass=W, sent=0, valid=0,
                 key_rows=0, resends=0, vector_B=sum(len(v[0]) for v in generated.values()),
                 proof_B=sum(len(v[1]) for v in generated.values()), sealed_B=sum(map(len, packets.values())),
                 prepare_ms=(t0-start)*1000, prove_ms=(t1-t0)*1000, verify_ms=(t2-t1)*1000,
                 recover_ms=0.0, open_ms=0.0)

    def finish(status, z=None):
        stats.update(outcome=status, wall_ms=1000*(perf_counter()-start),
                     cpu_ms=1000*(process_time()-cpu))
        stats["worker_task_cpu_ms"] = 1000*(workers.busy_s-prev_cpu) if workers else 0.0
        stats["schedule"] = schedule
        return z, stats

    if review is not None:
        evidence = H(D, "admission", gamma, S, scale, leaves,
                     [(i, H(*generated[i])) for i in members])
        action = review.decide(S, evidence)
        if action != "release":
            return finish(action)
    if len(S) < 4:
        return finish("admission_stop")
    ws = tuple(weights[i] for i in S)
    frozen = H(D, "freeze", gamma, S, ws, W, leaves)
    # A shared transcript and coherent state are assumptions in this simulation.
    gates = {}
    for i in S:
        pk[i].verify(signers[i].sign(frozen), frozen)
        gates[i] = LocalGate(frozen)
    if len(R) < T:
        return finish("threshold_stop")
    if pending and pending[0] in S and pending[1] in R:
        i,j = pending
        deliver(i,j)
        stats["resends"] += 1
        if not accepts_share(A, commits[i], j, local[i,j]):
            return finish("repair_stop")
    weighted = tuple(tuple(scaled([commits[i][k][b] for i in S], ws) for b in range(2))
                     for k in range(T))
    records = {}
    for j in R:
        gates[j].take(frozen)
        v = p.vsum(tuple(weights[i]*x for x in local[i,j]) for i in S)
        if j in bad_response:
            v = _wire_error(v)
        raw = pack(v)
        msg = H(D, "reply", frozen, R, j, raw)
        pk[j].verify(signers[j].sign(msg), msg)
        stats["sent"] += 1
        v = unpack(raw)
        if accepts_share(A, weighted, j, v):
            records[j] = v
    stats["valid"] = len(records)
    if len(records) < T:
        return finish("response_stop")
    key = p.interpolate(records)
    if corrupt_key:
        key = _wire_error(key)
    check_key(A, weighted[0], key)
    stats["key_rows"] = 2
    t3 = perf_counter()
    stats["recover_ms"] = 1000*(t3-t2)
    # Existing FedFE application decoder. Input is the authorized aggregate only.
    decoder = p.make_table(-31*W, 31*W, OutputEncoding(g.generator))
    readers = [bp.Reader(generated[i][0], g) for i in S]
    out = []
    for row in pub[S[0]].bases(range(d)):
        total = scaled([reader.point() for reader in readers], ws)
        plain = g.sub(total, g.dot(row, key))
        out.append(decoder(OutputEncoding(plain)))
    stats["open_ms"] = 1000*(perf_counter()-t3)
    return finish("ok", tuple(out))
