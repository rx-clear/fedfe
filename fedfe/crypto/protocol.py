"""五客户端、单机协议实验，可在服务端并行验证范围证明。所有实验材料均为一次性模拟材料。"""

from hashlib import sha256, sha512
from math import isqrt
from secrets import randbelow, token_bytes
from time import perf_counter, process_time
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from py_ecc.bls.hash_to_curve import hash_to_G1, hash_to_G2
from py_ecc.bls.point_compression import compress_G1, compress_G2
from py_ecc.optimized_bls12_381 import (
    G1,
    G2,
    Z1,
    FQ2,
    add,
    neg,
    multiply,
    eq,
    curve_order as P,
    pairing,
    final_exponentiate,
)


import numpy as np
from fedfe.crypto import block_proof as bp
from fedfe.crypto.verification import verification_pool
from fedfe.core.model import (
    make_data,
    initial,
    local_updates,
    evaluate as metrics,
)
from fedfe.core.output_data import save
from fedfe.range_check.policy import encode_round, SCALES

L, H, T, F = -31, 31, 3, 2
SCALE, DIM, BITS = 512, 16, 6
U = (1, 2, 3, 4, 5)
W = {}


def fedparams(theta, scale):
    return (
        np.asarray(theta, dtype=">f8").tobytes(),
        "tanh16-local-v2",
        tuple(theta.shape),
        "3x0.15+1x0.1",
        "even",
        DIM,
        scale,
        L,
        H,
        "joint",
        32,
    )


def require(test, name):
    if not test:
        raise ValueError(name)


def enc(v):
    """仅编码本程序的内部数据类型，挑战的每一层都有类型及长度。"""
    if isinstance(v, bytes):
        tag, data = b"b", v
    elif isinstance(v, str):
        tag, data = b"s", v.encode()
    elif isinstance(v, int):
        tag, data = b"i", str(v).encode()
    elif isinstance(v, tuple) and len(v) == 3 and isinstance(v[0], FQ2):
        tag, data = b"2", b"".join(n.to_bytes(48, "big") for n in compress_G2(v))
    elif isinstance(v, tuple) and len(v) == 3 and type(v[0]) is type(G1[0]):
        tag, data = b"1", compress_G1(v).to_bytes(48, "big")
    elif isinstance(v, (tuple, list)):
        tag, data = b"l", b"".join(enc(i) for i in v)
    else:
        raise TypeError(type(v))
    return tag + len(data).to_bytes(4, "big") + data


def digest(*values):
    return sha256(enc(values)).digest()


def challenge(*values):
    return int.from_bytes(sha512(enc(("DMCFE-demo-v2", values))).digest(), "big") % P


def h1(*v):
    return hash_to_G1(enc(v), b"DMCFE_DEMO_BLS12381G1_XMD:SHA-256_SSWU_RO_", sha256)


def h2(*v):
    return hash_to_G2(enc(v), b"DMCFE_DEMO_BLS12381G2_XMD:SHA-256_SSWU_RO_", sha256)


def randvec(n):
    return tuple(randbelow(P) for _ in range(n))


def mul(A, n):
    return multiply(A, n % P)


def sub(A, B):
    return add(A, neg(B))


def gsum(points):
    pts = iter(points)
    total = next(pts)
    for point in pts:
        total = add(total, point)
    return total


def lin(bases, scalars):
    return gsum(mul(b, x) for b, x in zip(bases, scalars, strict=True))


def vsum(vectors):
    return tuple(sum(col) % P for col in zip(*vectors, strict=True))


def evaluate(coefs, j):
    return vsum(tuple(x * pow(j, k, P) for x in row) for k, row in enumerate(coefs))


def interpolate(records):
    require(len(records) >= T, "门限不足")
    I = sorted(records)[:T]
    terms = []
    for j in I:
        a = 1
        for k in I:
            if j != k:
                a = a * (-k) * pow(j - k, -1, P) % P
        terms.append(tuple(a * v for v in records[j]))
    return vsum(terms)


def signed(sk, *body):
    return sk.sign(digest(*body))


def valid(pk, sig, *body):
    try:
        pk.verify(sig, digest(*body))
        return True
    except InvalidSignature:
        return False


# 广义 Schnorr。每一行的系数格式为 (见证下标, 群基)，可横跨同阶 G1 与 G2。
def apply_rows(rows, z):
    return tuple(gsum(mul(base, z[key]) for key, base in row) for row in rows)


def prove_lin(ctx, rows, Y, witness):
    r = randvec(len(witness))
    c = challenge("linear", ctx, rows, Y, apply_rows(rows, r))
    return c, tuple((a + c * b) % P for a, b in zip(r, witness, strict=True))


def check_lin(ctx, rows, Y, proof, n):
    c, z = proof
    if len(z) != n or any(not 0 <= x < P for x in (c, *z)):
        return False
    A = tuple(sub(a, mul(b, c)) for a, b in zip(apply_rows(rows, z), Y, strict=True))
    return c == challenge("linear", ctx, rows, Y, A)


# 向量 Pedersen 承诺。第 5 个值为盲化量。位承诺另用独立的 J。
BASE = J = None  # 由 setup_system 建立


def com(v):
    return lin(BASE, v)


def check_share(Cs, j, v):
    return (
        len(v) == 5
        and all(0 <= x < P for x in v)
        and j in U
        and eq(com(v), lin(Cs, [pow(j, k, P) for k in range(T)]))
    )


def key_rows(A):
    return [list(enumerate(row)) for row in A]


def dk_rows(A, V, w):
    return (
        key_rows(A)
        + [list(enumerate(BASE, start=2))]
        + [[(h, mul(G2, w)), (2 + 2 * h, V[0]), (3 + 2 * h, V[1])] for h in range(2)]
    )


def mask(v, V):
    return tuple(lin(V, v[2 * j : 2 * j + 2]) for j in range(2))


def pairing_diff(c, base, D):
    # py_ecc 的输入顺序为 G2, G1。三个 Miller loop 共用最终幂运算。
    q = pairing(G2, c, final_exponentiate=False)
    for g, d in zip(base, D, strict=True):
        q *= pairing(d, neg(g), final_exponentiate=False)
    return final_exponentiate(q)


def make_table(lo, hi, g):
    count = hi - lo + 1
    require(0 < count <= P, "解码区间非法")
    step = isqrt(count - 1) + 1
    baby = {tuple((g**j).coeffs): j for j in range(step)}
    jump = g ** ((-step) % P)

    def decode(Z):
        Q = Z * (g ** ((-lo) % P))
        for j in range((count + step - 1) // step):
            r = baby.get(tuple(Q.coeffs))
            if r is not None and j * step + r < count:
                z = lo + j * step + r
                if g ** (z % P) == Z:
                    return z
            Q *= jump
        raise ValueError("无合法解码")

    return decode


def repair_plan(missing, t):
    """选出能以最少原包补发量凑齐 t 条完整列的在线持有者。成本按包数计。"""
    if len(missing) < t:
        return None
    ranked = sorted(missing, key=lambda j: (len(missing[j]), j))
    return [(i, j) for j in ranked[:t] for i in sorted(missing[j])]


def sealkey(my, their, AAD, context):
    secret = my.exchange(their)
    require(secret != bytes(32), "无效共享值")
    return HKDF(hashes.SHA256(), 32, context, AAD).derive(secret)


def scalar_bytes(vec):
    require(len(vec) == 5 and all(0 <= v < P for v in vec), "标量编码错误")
    return b"".join(v.to_bytes(32, "big") for v in vec)


def scalar_read(raw):
    require(len(raw) == 160, "份额长度错误")
    vec = tuple(int.from_bytes(raw[k : k + 32], "big") for k in range(0, 160, 32))
    require(all(0 <= v < P for v in vec), "标量不在域内")
    return vec


def selected_weights(survivors):
    return tuple(W[i] if i in survivors else 0 for i in U)


# 算法 1。只在一次独立训练任务开始时调用。命名的标准曲线参数由 py_ecc 提供。
def setup_system():
    global BASE, J
    require(
        0 <= F < T
        and len(U) >= max(T, F + 2)
        and SCALE > 0
        and DIM > 0
        and L <= H
        and 2 * ((1 << BITS) - 1) < P,
        "公开参数无效",
    )
    BASE = tuple(h1("vss", k) for k in range(5))
    J = bp.base("range")
    require(
        len({enc(b) for b in (*BASE, J)}) == 6 and all(not eq(b, Z1) for b in (*BASE, J)),
        "无效公共基",
    )
    gt = pairing(G2, G1)
    require(gt != gt.one(), "退化配对")
    system_id = digest(
        "FL-precomp-v1",
        "BLS12-381",
        P,
        G1,
        G2,
        BASE,
        J,
        "X25519/HKDF-SHA256/ChaCha20Poly1305/Ed25519",
        "sha256/sha512",
    )
    return system_id, gt


# 算法 2。模拟外部身份核对后已认证的公钥表。登记不收集客户端的样本数。
def register_clients(system_id):
    sk = {i: Ed25519PrivateKey.generate() for i in (0, *U)}
    pk = {i: k.public_key() for i, k in sk.items()}
    pinned = {i: k.public_bytes_raw() for i, k in pk.items()}
    entries = {}
    require(len(set(pinned.values())) == len(pinned), "身份公钥重复")
    for i in U:
        xi = i
        proposal = ("join", system_id, i, pinned[i], xi)
        sig = signed(sk[i], *proposal)
        require(0 < xi < P and i not in entries and valid(pk[i], sig, *proposal), "身份核验失败")
        entries[i] = (i, pinned[i], xi)
    reg_id = digest("directory", system_id, pinned[0], tuple(entries[i] for i in U))
    cert = signed(sk[0], "directory", reg_id)
    require(valid(pk[0], cert, "directory", reg_id), "目录签名错误")
    return sk, pk, reg_id


# 算法 3 的离线准备及材料管理，随后在线签认与共享。
def profile(reg_id, i):
    # 原型目录固定，求值点 xi_j=j。参数或目录改变时，原有材料不再匹配。
    return digest("profile", reg_id, i, T, DIM, L, H, U)


def prepare_one(reg_id, i):
    # 无轮号、模型、权重、私有训练集或本轮在线名单输入。
    coeffs = tuple(randvec(5) for _ in range(T))
    return dict(
        owner=i,
        slot=token_bytes(16),
        profile=profile(reg_id, i),
        eph=X25519PrivateKey.generate(),
        s=randvec(2),
        m=coeffs[0],
        commitments=tuple(com(v) for v in coeffs),
        values={j: evaluate(coeffs, j) for j in U},
    )


class LocalSlots:
    """一个客户端的单进程状态，没有网络或磁盘接口。只有当前待用的一份。"""

    def __init__(self, i):
        self.i = i
        self.ready = None
        self.spent = set()
        self.sessions = set()

    def fill(self, reg_id):
        require(self.ready is None, "已有未用材料")
        self.ready = prepare_one(reg_id, self.i)

    def take(self, reg_id, session):
        require(session not in self.sessions, "重复尝试")
        require(self.ready is not None, "材料不足")
        item, self.ready = self.ready, None
        require(item["slot"] not in self.spent, "拒绝重复使用材料")
        self.spent.add(item["slot"])  # 使用前消耗。异常、中止、成功均不放回。
        require(
            item["owner"] == self.i and item["profile"] == profile(reg_id, self.i),
            "材料归属、目录或参数不匹配",
        )
        self.sessions.add(session)
        return item


def secure_round(theta, updates, registration, gt, stores, parent, round_no, incident,
                 *, scale, previous_scale, verifier, compare_verification=False,
                 proof_module=bp, timing=None,
                 test_invalid_proofs=(), test_trace=None, scale_review=None, meter=None, distribution=None):
    """Optional test injection corrupts proof bytes before signing, never the decision."""
    if meter is not None:
        from fedfe.crypto.cost_meter import payload_sizes
        require(not compare_verification, "Cost mode requires one verification pass")
    require(not (incident and test_invalid_proofs), "Use one fault scenario per round")
    faulty = (5,) if incident else tuple(test_invalid_proofs)
    require(set(faulty) <= set(U) and len(faulty) == len(set(faulty)), "Invalid test participants")
    if test_trace is not None:
        test_trace.update(uploads=[], responses=[], checked=[], accepted=[])
    require(scale in SCALES, "未知的量化缩放系数")
    case = "fault" if incident else ("invalid_proof" if faulty else "clean")
    sk, pk, reg_id = registration
    r, attempt, roster = round_no, 1, U
    if scale_review is not None:
        # Same model, registration, parent, round and weights across attempts.
        context = digest("review-model", reg_id, r, parent or b"", tuple(W.items()),
                         fedparams(theta, SCALES[0]), scale_review.reports)
        attempt, roster, previous = scale_review.begin(context, scale)
        require(set(updates) <= set(roster) <= set(U), "Unexpected participant")
        require(set(faulty) <= set(roster), "Fault outside roster")
    if r == 1:
        require(parent is None, "首轮不接受父记录")
        anchor = digest("initial-model", reg_id, fedparams(theta, scale))
    else:
        require(parent is not None, "缺少上一轮成功记录")
        decision, signature = parent
        require(valid(pk[0], signature, *decision), "历史记录签名无效")
        tag, directory, version, prior_freeze, members, mass, last_z, last_model = decision
        require(
            tag == "commit"
            and directory == reg_id
            and version == r - 1
            and previous_scale in SCALES
            and last_model == fedparams(theta, previous_scale),
            "历史记录与当前轮次或模型不匹配",
        )
        require(len(last_z) == DIM and mass == sum(W[i] for i in members) > 0, "历史记录格式错误")
        anchor = digest("parent", decision, signature)
    post = {4} if incident else set()
    drops = {(4, 1)} if incident else set()
    times = {}
    start = perf_counter()

    def mark(name):
        nonlocal start
        now = perf_counter()
        times[name] = now - start
        start = now
        if meter is None:
            print(f"[{r}] {case} {name}  {times[name]:.3f} s", flush=True)

    sid = token_bytes(32)
    base = digest(
        "fed-range-only-v1",
        reg_id,
        r,
        attempt,
        sid,
        roster,
        list(W.items()),
        T,
        F,
        fedparams(theta, scale),
        "deadlines-demo",
        "range-only-v1",
        anchor,
    )
    if scale_review is not None:
        base = digest("review-v1", base, scale_review.reports, previous)
        if test_trace is not None:
            test_trace.update(attempt=attempt, session=sid.hex(), previous=previous.hex(),
                              roster=list(roster), scale=scale)
    holders = roster
    if distribution is not None:
        holders = distribution.holders(roster,r,attempt)
        require(len(holders)>=T and set(holders)<=set(roster), "份额接收名单错误")
        base = digest("distribution-v1",base,distribution.mode,distribution.label,holders)
    require(valid(pk[0], signed(sk[0], "policy", base), "policy", base), "配置签名")
    require(all(1 <= W[i] < P for i in U), "权重错误")
    mark("配置签发")
    batch = {i: stores[i].take(reg_id, (r, sid)) for i in roster}
    # 下列字典是各客户端本地状态的单进程模拟，不作为服务器的协议输入。
    eph = {i: batch[i]["eph"] for i in roster}
    ek = {i: k.public_key() for i, k in eph.items()}
    proposals = [(i, W[i], ek[i].public_bytes_raw()) for i in roster]
    votes = [(v, signed(sk[v[0]], "weight", base, *v)) for v in proposals]

    def agree(v, sig):
        i, wi, key = v
        return (
            i in roster
            and wi == W[i]
            and key == ek[i].public_bytes_raw()
            and valid(pk[i], sig, "weight", base, *v)
        )

    U1 = tuple(v[0] for v, sig in votes if agree(v, sig))
    require(U1 == roster and len(set(v[2] for v in proposals)) == len(U1), "权重确认失败")
    config = digest("agreed", base, votes)
    certificate = signed(sk[0], "round-0", config)
    require(valid(pk[0], certificate, "round-0", config), "权重表签名")
    mark("R0 权重与传输公钥")
    # Round 1。生成可验证份额并通过服务器的独立密文缓存转发。
    A = tuple(tuple(h1(config, "key", b, j) for j in range(2)) for b in range(2))
    s = {i: batch[i]["s"] for i in U1}
    K = {i: tuple(lin(row, s[i]) for row in A) for i in U1}
    C = {i: batch[i]["commitments"] for i in U1}
    reg = {i: digest("reg", config, i, K[i], C[i]) for i in U1}

    def aad(i, j, ctx):
        return enc(("vss-v2", ctx, i, j, j, reg[i], ek[i].public_bytes_raw(), ek[j].public_bytes_raw()))

    def seal(i, j):
        a = aad(i, j, config)
        k = sealkey(eph[i], ek[j], a, config)
        nonce = token_bytes(12)
        ct = ChaCha20Poly1305(k).encrypt(nonce, scalar_bytes(batch[i]["values"][j]), a)
        return nonce + ct

    # 缓存中只有密封的字节串，签名清单与其分开保存。自己的份额留本地。
    cache = {(i, j): seal(i, j) for i in U1 for j in holders if i != j}
    paths = {}
    def make_directory(i):
        if distribution is None:
            return [(j,digest(cache[i,j])) for j in holders if j!=i],{}
        return distribution.directory(reg[i],i,holders,cache,digest)
    manifest = {i: make_directory(i)[0] for i in U1}
    stamps = {i: signed(sk[i], "manifest", reg[i], manifest[i]) for i in U1}

    def registered(i):
        # The relay derives paths locally from the sealed packets it received.
        observed,branches = make_directory(i)
        if manifest[i]!=observed or not valid(pk[i],stamps[i],"manifest",reg[i],manifest[i]):
            return False
        paths.update(branches)
        return True

    U2 = tuple(i for i in U1 if registered(i))
    require(U2 == U1, "本次承诺交存不完整")
    gamma = digest("ready", config, [(i, reg[i], manifest[i], stamps[i]) for i in U2])
    ready_sig = signed(sk[0], "round-1", gamma)
    require(valid(pk[0], ready_sig, "round-1", gamma), "准备名单签名")

    def decrypt_packet(i, j, packet, ctx):
        a = aad(i, j, ctx)
        key = sealkey(eph[j], ek[i], a, ctx)
        data = ChaCha20Poly1305(key).decrypt(packet[:12], packet[12:], a)
        return scalar_read(data)

    stored = {(i, i): batch[i]["values"][i] for i in holders}

    def deliver(i, j, packet):
        if (
            i not in U2
            or j not in holders
            or i == j
            or (distribution is None and digest(packet) != dict(manifest[i]).get(j))
            or (distribution is not None and not distribution.accepts(
                reg[i],i,j,holders,packet,manifest[i],paths,digest))
            or not valid(pk[i], stamps[i], "manifest", reg[i], manifest[i])
        ):
            return False
        try:
            v = decrypt_packet(i, j, packet, config)
        except (InvalidTag, ValueError):
            return False
        if not check_share(C[i], j, v):
            return False
        if (i, j) in stored and stored[i, j] != v:
            return False
        stored[i, j] = v
        return True

    lost = set(drops)
    for (i, j), packet in cache.items():
        if (i, j) not in lost:
            require(deliver(i, j, packet), "首发校验错误")
    V = tuple(h2(gamma, "mask", j) for j in range(2))

    def public(i):
        return bp.Public("joint", DIM, 32, reg_id, digest(r, attempt, sid), gamma, i, A, K[i], J)

    u = public(U2[0]).bases(range(DIM))
    require(any(not eq(point, mul(G2, 0)) for point in V), "零向量")
    mark("R1 承诺登记、密封与首发验收")
    if meter is not None:
        meter.mark("preflight_ns")

    def upload(i, x):
        begin = perf_counter()
        cipher, proof = proof_module.prove(public(i), s[i], x)
        if timing is not None:
            timing["generation_s"] = timing.get("generation_s", 0.0) + perf_counter() - begin
        if test_trace is not None:
            test_trace["uploads"].append(i)
        if i in faulty:
            # 在签名前模拟一份错误的分块证明，长度不变，密文与密钥份额保持原样。
            proof = proof[:-1] + bytes([proof[-1] ^ 1])
        cts = (cipher, proof)
        vec = batch[i]["m"]
        D = tuple(add(mul(G2, W[i] * s[i][j]), m) for j, m in enumerate(mask(vec, V)))
        pi = prove_lin((gamma, "dk", i, W[i]), dk_rows(A, V, W[i]), (*K[i], C[i][0], *D), (*s[i], *vec))
        body = (gamma, "up", i, cts, D, pi)
        return body, signed(sk[i], *body)

    def check_dk(i, D, pi, w):
        return check_lin((gamma, "dk", i, w), dk_rows(A, V, w), (*K[i], C[i][0], *D), pi, 7)

    def authenticated(i, pkg):
        body, sigma = pkg
        if body[:3] != (gamma, "up", i) or not valid(pk[i], sigma, *body):
            return False
        cts, D, pi = body[3:]
        if not check_dk(i, D, pi, W[i]):
            return False
        return len(cts) == 2

    packages = {}
    for i in U2:
        if i not in updates:
            continue  # This client could not submit at the declared fixed scale.
        packages[i] = upload(i, updates[i])
        if meter is None:
            print(f"  round {r} client {i}/{len(U2)} prepared", flush=True)
    del updates
    mark("客户端密文与证明")
    if meter is not None:
        meter.mark("upload_ns")
    jobs = [(public(i), *pkg[0][3]) for i, pkg in packages.items() if authenticated(i, pkg)]
    if meter is not None:
        meter.mark("authentication_ns")
    proofs = verifier.check(jobs, compare=compare_verification, serial_first=(r % 2 == 1))
    if meter is not None:
        meter.mark("proof_check_ns")
    # The optional serial replay is instrumentation, outside the protocol clock.
    start += proofs.serial_seconds or 0
    S = proofs.accepted
    if test_trace is not None:
        test_trace.update(checked=list(proofs.checked), accepted=list(S))
    # Test assertions run after ordinary verification. They cannot choose S.
    for bad in faulty:
        if bad not in packages:
            continue
        body, auth = packages[bad]
        cts, D, pi = body[3:]
        require(
            valid(pk[bad], auth, *body) and check_dk(bad, D, pi, W[bad]) and not bp.verify(public(bad), *cts),
            "错误证明样本应通过签名和份额校验，且未通过分块证明验证",
        )
        require(bad not in S, "无效的分块证明被接受")
    if meter is not None:
        meter.mark("guard_ns")
        args = votes,K,C,manifest,stamps,cache,packages,certificate,ready_sig
        meter.data.update(payload_sizes(*args) if distribution is None
                          else distribution.sizes(holders,paths,*args))
        meter.mark("accounting_ns")
    if scale_review is not None:
        # Neither the first release phase nor recovery runs if the scale changes.
        evidence = digest("review-decision", gamma, S, scale, attempt,
                          tuple((i, digest(packages[i])) for i in packages))
        action = scale_review.decide(S, evidence)
        if test_trace is not None:
            test_trace.update(action=action, evidence=evidence.hex(),
                              ciphertext_proof_bytes=sum(len(ct)+len(pi) for (body, _) in packages.values()
                                                         for ct,pi in (body[3],)),
                              sealed_share_bytes=sum(map(len,cache.values())))
        if meter is not None:
            meter.mark("review_ns")
        if action != "release":
            return None, S, times
    effective = selected_weights(S)
    total = sum(effective)
    if len(S) < max(T, F + 2):
        return None, S, times
    require(0 < (H - L) * total < P, "权重总和越界")

    def freeze(ctx, weights, members):
        return digest(
            "freeze",
            ctx,
            members,
            weights,
            sum(weights),
            [(i, digest(packages[i])) for i in members],
        )

    tau = freeze(gamma, effective, S)
    sig = signed(sk[0], "freeze", tau)
    require(valid(pk[0], sig, "freeze", freeze(gamma, selected_weights(S), S)), "冻结签名失败")
    mark("R2 验收与冻结")
    if meter is not None:
        meter.mark("accept_ns")
    # 算法 5。补发、响应和门限恢复。
    # Round 3a。只调用在线者。不会请求已离线者的私钥或明文。
    B = tuple(i for i in S if i in holders and i not in post)

    def status(j):
        missing = tuple(i for i in S if (i, j) not in stored)
        signature = signed(sk[j], "missing", tau, j, missing)
        require(j in S and valid(pk[j], signature, "missing", tau, j, missing), "状态签名错误")
        return missing

    gaps = {j: status(j) for j in B}
    plan = repair_plan(gaps, T)
    if plan is None and distribution is not None:
        if test_trace is not None:
            test_trace.update(action="insufficient_holders")
        return None,S,times
    require(plan is not None, "门限不足")
    for i, j in plan:
        require(i in S and j in B and deliver(i, j, cache[i, j]), "补发未通过")
    after = {j: status(j) for j in B}
    eligible = tuple(j for j in B if not after[j])
    require(len(eligible) >= T, "恢复条件不足")
    release = digest("release", tau, eligible)
    permit = signed(sk[0], release)
    mark("R3 缺件核对与补发")
    Csum = [gsum(C[i][h] for i in S) for h in range(T)]
    seen = {}

    def answer(j, request):
        if test_trace is not None:
            test_trace["responses"].append(j)
        require(
            request == digest("release", tau, eligible)
            and j in eligible
            and valid(pk[0], permit, request)
            and valid(pk[0], sig, "freeze", tau),
            "名单错误",
        )
        require(seen.setdefault(j, tau) == tau and not status(j), "冲突名单或份额不足")
        v = vsum(stored[i, j] for i in S)
        return j, v, signed(sk[j], "answer", request, j, v)

    def receive(records, request):
        if request != release or not valid(pk[0], permit, request):
            return None
        ready = {}
        for j, v, sigma in records:
            if (
                j in eligible
                and valid(pk[j], sigma, "answer", request, j, v)
                and check_share(Csum, j, v)
            ):
                ready[j] = v
        if len(ready) < T:
            return None
        recovered = interpolate(ready)
        return recovered if eq(com(recovered), Csum[0]) else None

    records = [answer(j, release) for j in eligible]
    if meter is not None:
        meter.mark("recover_ns")
    require(receive(records[: T - 1], release) is None, "不足门限应停止")
    if meter is not None:
        meter.mark("guard_ns")
    vec = receive(records, release)
    require(vec is not None, "恢复失败")
    Dsum = tuple(gsum(packages[i][0][4][h] for i in S) for h in range(2))
    dk = tuple(sub(d, m) for d, m in zip(Dsum, mask(vec, V)))
    mark("门限恢复与合成")
    if meter is not None:
        meter.mark("recover_ns")

    # 算法 6。先校验聚合功能密钥。
    def verify_final(d):
        return all(
            pairing_diff(gsum(mul(K[i][b], W[i]) for i in S), A[b], d) == gt.one() for b in range(2)
        )

    require(verify_final(dk), "两行密钥校验失败")
    mark("双行验钥")
    if meter is not None:
        meter.mark("keycheck_ns")
    decode = make_table(L * total, H * total, gt)
    z = []
    readers = {i: bp.Reader(packages[i][0][3][0]) for i in S}
    for k in range(DIM):
        agg = gsum(mul(readers[i].point(), W[i]) for i in S)
        z.append(decode(pairing_diff(agg, u[k], dk)))
    if timing is not None:
        timing["sum_ready"] = perf_counter()
        timing["sum_ready_cpu"] = process_time()
    mark("解密与有界解码")
    if meter is not None:
        meter.mark("decode_ns")
    require(len(eligible) >= T and len(set(eligible)) == len(eligible), "响应者错误")

    z = np.asarray(z, dtype=np.int64)
    new = theta + (z / (total * scale)).reshape(theta.shape)
    decision = ("commit", reg_id, r, tau, S, total, tuple(z.tolist()), fedparams(new, scale))
    receipt = (decision, signed(sk[0], *decision))
    require(valid(pk[0], receipt[1], *decision), "决议签名失败")
    mark("签发终态")
    if meter is not None:
        meter.mark("terminal_ns")
    first = packages[S[0]][0][3]
    info = dict(
        round=r,
        case=case,
        accepted=" ".join(map(str, S)),
        **proofs.metrics(),
        rejected_bad_proof=" ".join(str(i) for i in faulty if i in packages),
        offline_after_accept="4" if incident and 4 in S else "",
        sample_weights=" ".join(str(W[i]) for i in U),
        effective_weights=" ".join(map(str, effective)),
        responders=" ".join(map(str, eligible)),
        weight_sum=total,
        retransmits=len(plan),
        key_rows_verified=2,
        threshold=T,
        parent_digest=anchor.hex(),
        commit_digest=digest("parent", *receipt).hex(),
        ct_bytes_one=len(first[0]),
        block_bytes_one=len(first[1]),
    )
    return (z, new, receipt, info), S, times


def run_crypto(folder, dataset="WDBC", split="iid", seed=11, rounds=2, fault=True, full_pool=False,
               *, quantization="dynamic", scale=None, verify_workers=1, compare_verification=False):
    """Reuse one range-proof verifier for the entire experiment."""
    if compare_verification and verify_workers == 1:
        raise ValueError("Comparison requires at least two verification workers")
    with verification_pool(bp, verify_workers) as verifier:
        return _run_crypto(folder, dataset, split, seed, rounds, fault, full_pool,
                           quantization, scale, verifier, compare_verification)


def _run_crypto(folder, dataset, split, seed, rounds, fault, full_pool,
                quantization, scale, verifier, compare_verification):
    """依次使用每一轮已验收的解密结果。明文加权和仅由测试驱动用于独立核对。"""
    global DIM
    local = make_data(dataset, split, seed, full_pool)
    theta, private = initial(local, dataset, seed)
    DIM = int(theta.size)
    W.clear()
    W.update({i: len(local[i - 1][1]) for i in U})
    begin = perf_counter()
    system, gt = setup_system()
    registration = register_clients(system)
    stores = {i: LocalSlots(i) for i in U}
    setup = perf_counter() - begin
    save(
        folder,
        "setup.csv",
        [
            dict(
                dataset=dataset,
                seed=seed,
                split=split,
                dimension=DIM,
                setup_and_registration_seconds=setup,
            )
        ],
    )
    history = []
    preflight = []
    coordinates = []
    receipt = None
    result = "completed"
    for r in range(1, rounds + 1):
        incident = fault and r == 2
        delta, candidates = local_updates(local, theta, private)
        batch = encode_round(delta, mode=quantization, scale=scale, proof=True)
        require((L, H) == (-batch.limit, batch.limit), "范围设置不匹配")
        q = batch.values
        fits = batch.accepted()
        # A client that cannot prove its unmodified value does not upload.
        # Every submitted package still goes through the regular verifiers.
        updates = {i: q[i - 1].tolist() for i in U if fits[i - 1]}
        excluded = " ".join(str(i) for i in U if i not in updates)
        preflight.append(dict(round=r, **batch.diagnostics(), excluded_before_upload=excluded))
        save(folder, "quantization.csv", preflight)
        if len(updates) < max(T, F + 2):
            result = "insufficient_contributors"
            break
        begin = perf_counter()
        for i in U:
            stores[i].fill(registration[2])
        offline = perf_counter() - begin
        expected = tuple(i for i in updates if not (incident and i == 5))
        report, S, times = secure_round(
            theta, updates, registration, gt, stores, receipt, r, incident,
            scale=batch.scale, previous_scale=history[-1]["scale"] if history else None,
            verifier=verifier, compare_verification=compare_verification,
        )
        require(S == expected, "加密验收名单与本地独立检查不同")
        if report is None:
            result = "insufficient_contributors"
            break
        z, new, next_receipt, info = report
        if history:
            require(history[-1]["commit_digest"] == info["parent_digest"], "父记录不一致")
        total = sum(W[i] for i in expected)
        clear = sum(W[i] * q[i - 1] for i in expected)
        require(np.array_equal(z, clear) and total == info["weight_sum"], "密文聚合与明文加权和不一致")
        require(
            np.array_equal(new, theta + (clear / (batch.scale * total)).reshape(theta.shape)),
            "模型更新不一致",
        )
        private = [candidates[i - 1] if i in S else private[i - 1] for i in U]
        theta, receipt = new, next_receipt
        info.update(
            **batch.diagnostics(),
            excluded_before_upload=excluded,
            equal_coordinates=int((z == clear).sum()),
            max_abs_error=int(max(abs(z - clear))),
            offline_s=offline,
            protocol_s=sum(times.values()),
            **metrics(local, theta, private),
            **times,
        )
        history.append(info)
        for index, (plain, decrypted) in enumerate(zip(clear, z, strict=True)):
            coordinates.append(
                dict(
                    round=r,
                    coordinate=index + 1,
                    clear_integer=plain,
                    decrypted_integer=decrypted,
                    abs_error=abs(plain - decrypted),
                )
            )
        save(folder, "crypto_rounds.csv", history)
        save(folder, "crypto_coordinates.csv", coordinates)
        print(f"Round {r}: {S}, {DIM}/{DIM} coordinates match. Max error 0.", flush=True)
    save(
        folder,
        "crypto_status.csv",
        [dict(status=result, completed_rounds=len(history), requested_rounds=rounds)],
    )
    print("Crypto:", result, len(history), "/", rounds, flush=True)
    return result
