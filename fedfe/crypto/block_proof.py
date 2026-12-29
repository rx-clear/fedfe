#!/usr/bin/env python3
"""第 5.4.2 节的独立研究原型。仅用于本地正确性检查和测量证明字节数。
Python 3.12, python -m pip install py-ecc==8.0.0
python -m fedfe.crypto.block_proof            # 包括 32 个坐标的三种对照
python -m fedfe.crypto.block_proof --quick    # 只做小样本回归
python -m fedfe.crypto.block_proof --extra    # 另测 16 和 160 个坐标的联合证明

提供给实验的配置、A、K、J、会话摘要来自可信的登记记录。示例用本地材料模拟。
没有网络、训练、DK 证明、签名、掉线恢复或持久化状态。py_ecc 不提供恒定时间保证。
"""

import argparse
import hashlib
import itertools
import secrets
from time import perf_counter_ns
from dataclasses import dataclass, replace
from py_ecc.bls.hash_to_curve import hash_to_G1
from py_ecc.bls.point_compression import compress_G1, decompress_G1
from py_ecc.optimized_bls12_381 import (
    G1,
    Z1,
    add,
    neg,
    multiply,
    eq,
    curve_order as P,
)

W = (1, 2, 4, 8, 16, 31)
M = len(W)
DST = b"FL-BlockProof-v1-BLS12381G1_XMD:SHA-256_SSWU_RO_"
MODES = ("coord", "linear", "joint")


def enc(x):
    """测试用自描述编码。列表由其元素个数及各项的规范编码组成。"""
    if isinstance(x, bytes):
        return b"B" + len(x).to_bytes(8, "big") + x
    if isinstance(x, str):
        return b"T" + enc(x.encode("utf-8"))
    if type(x) is int:
        return b"I" + x.to_bytes(8, "big", signed=True)
    if isinstance(x, (tuple, list, range)):
        return b"L" + len(x).to_bytes(8, "big") + b"".join(enc(y) for y in x)
    raise TypeError("无法编码")


def h(*x):
    return hashlib.sha256(enc(x)).digest()


def fs(tag, *x):
    return int.from_bytes(hashlib.sha512(enc(("v1", tag, *x))).digest(), "big") % P


def base(*x):
    q = hash_to_G1(enc(x), DST, hashlib.sha256)
    if eq(q, Z1):
        raise ValueError("公共基为零")
    return q


def pt(q):
    return int(compress_G1(q)).to_bytes(48, "big")


def scalar(x):
    return x.to_bytes(32, "big")


def sample():
    return secrets.randbelow(P)


def mul(q, n):
    return neg(multiply(q, -n)) if n < 0 else multiply(q, n)


def sub(q, v):
    return add(q, neg(v))


def dot(row, z):
    return add(mul(row[0], z[0]), mul(row[1], z[1]))


def bits(x):
    if type(x) is not int or not -31 <= x <= 31:
        raise ValueError("量化值超出范围")
    v = x + 31
    high = int(v >= 31)
    v -= 31 * high
    return tuple((v >> b) & 1 for b in range(5)) + (high,)


class ReferenceGroup:
    """Default G1 operations. The server chooses the implementation locally."""
    generator = G1
    add = staticmethod(add)
    mul = staticmethod(mul)
    sub = staticmethod(sub)
    dot = staticmethod(dot)
    pt = staticmethod(pt)
    eq = staticmethod(eq)
    base = staticmethod(base)

    @staticmethod
    def decode(raw):
        q = decompress_G1(int.from_bytes(raw, "big"))
        if pt(q) != raw or not eq(multiply(q, P), Z1):
            raise ValueError("群点编码或子群检查失败")
        return q


@dataclass(frozen=True)
class Public:
    group = ReferenceGroup
    mode: str
    d: int
    width: int
    system: bytes
    aid: bytes
    ready: bytes
    client: int
    A: tuple
    K: tuple
    J: tuple

    def blocks(self):
        if (
            self.mode not in MODES
            or type(self.d) is not int
            or self.d < 1
            or type(self.width) is not int
            or self.width < 1
            or (self.mode == "coord" and self.width != 1)
        ):
            raise ValueError("未注册的配置")
        for start in range(0, self.d, self.width):
            yield range(start, min(self.d, start + self.width))

    def bases(self, indexes):
        return tuple(tuple(self.group.base(self.ready, "data", k, ell) for ell in range(2)) for k in indexes)

    def statement(self, j, indexes, U, C, B):
        g = self.group
        cols = tuple(
            (k, g.pt(row[0]), g.pt(row[1]), g.pt(c), tuple(map(g.pt, bs)))
            for k, row, c, bs in zip(indexes, U, C, B, strict=True)
        )
        return h(
            "ct-statement-v1",
            self.mode,
            self.system,
            self.aid,
            self.ready,
            self.client,
            self.d,
            self.width,
            j,
            len(indexes),
            -31,
            31,
            W,
            g.pt(g.generator),
            g.pt(self.J),
            tuple(tuple(map(g.pt, row)) for row in self.A),
            tuple(map(g.pt, self.K)),
            cols,
        )


def new_example(d, width=32, mode="joint"):
    """单次示例，每次重新生成会话材料。coord 模式固定每块 1 个坐标。"""
    if mode == "coord":
        width = 1
    system = h("local-test", "v1", d, width, mode, W)
    aid = secrets.token_bytes(32)
    agreed = h("agreed", system, aid)
    A = tuple(tuple(base(agreed, "key", b, ell) for ell in range(2)) for b in range(2))
    secret = (sample(), sample())
    K = tuple(dot(row, secret) for row in A)
    ready = h("ready", agreed, tuple(map(pt, K)))
    return Public(mode, d, width, system, aid, ready, 7, A, K, base("range")), secret


def linear(pub, U, z):
    """顺序为两行密钥承诺，随后各坐标的密文与带权承诺。"""
    g = pub.group
    out = [g.dot(row, z) for row in pub.A]
    for a, row in enumerate(U):
        x, r = z[2 + 2 * a : 4 + 2 * a]
        out.extend((g.add(g.dot(row, z), g.mul(g.generator, x)),
                    g.add(g.mul(g.generator, x), g.mul(pub.J, r))))
    return tuple(out)


def challenge(pub, digest, T, pairs):
    first = tuple(map(pub.group.pt, T))
    if pub.mode == "joint":
        return fs("ct-joint-v1", digest, first, tuple(pairs))
    return fs("ct-linear-v1", digest, first)


def targets(pub, C, B):
    g = pub.group
    out = list(pub.K)
    for c, row in zip(C, B, strict=True):
        star = g.mul(g.generator, -31)
        for weight, point in zip(W, row, strict=True):
            star = g.add(star, g.mul(point, weight))
        out.extend((c, star))
    return tuple(out)


def prove_block(pub, secret, values, j, indexes, _open=None, *, timing=None):
    """所有随机量仅用于当前证明，示例在调用时生成，未计离线加速。"""
    g = pub.group
    if timing is not None:
        started = perf_counter_ns()
    U = pub.bases(indexes)
    if timing is not None:
        timing["bases_ns"] += perf_counter_ns() - started
    C, B, states, pairs = [], [], [], []
    witness = list(secret)
    for k, row in zip(indexes, U, strict=True):
        x = values[k]
        bitrow = bits(x)
        if timing is not None:
            started = perf_counter_ns()
        C.append(g.add(g.dot(row, secret), g.mul(g.generator, x)))
        if timing is not None:
            timing["cipher_ns"] += perf_counter_ns() - started
        bs, star = [], 0
        for bit, weight in zip(bitrow, W, strict=True):
            r, nu, ef, zf = sample(), sample(), sample(), sample()
            star = (star + weight * r) % P
            b = g.mul(pub.J, r)
            if bit:
                b = g.add(b, g.generator)
            bs.append(b)
            y_false = b if bit else g.sub(b, g.generator)
            Rtrue = g.mul(pub.J, nu)
            Rfalse = g.sub(g.mul(pub.J, zf), g.mul(y_false, ef))
            pair = (Rfalse, Rtrue) if bit else (Rtrue, Rfalse)
            pairs.append(tuple(map(g.pt, pair)))
            states.append((bit, r, nu, ef, zf))
        B.append(bs)
        witness.extend((x, star))
        if _open is not None:  # 仅交给客户端本地回调，严禁进上传包。
            _open(k, star)
    digest = pub.statement(j, indexes, U, C, B)
    masks = tuple(sample() for _ in witness)
    T = linear(pub, U, masks)
    e = challenge(pub, digest, T, pairs)
    z = tuple((a + e * w) % P for a, w in zip(masks, witness, strict=True))
    out = bytearray(b"".join(g.pt(b) for row in B for b in row))
    out.extend(scalar(e))
    out.extend(b"".join(map(scalar, z)))
    for n, (bit, r, nu, ef, zf) in enumerate(states):
        goal = e if pub.mode == "joint" else fs("ct-bit-v1", digest, n, pairs[n])
        et = (goal - ef) % P
        zt = (nu + et * r) % P
        e0, e1, z0, z1 = (ef, et, zf, zt) if bit else (et, ef, zt, zf)
        entry = (e0, z0, z1) if pub.mode == "joint" else (e0, e1, z0, z1)
        out.extend(b"".join(map(scalar, entry)))
    if timing is not None:
        started = perf_counter_ns()
    ct = b"".join(map(g.pt, C))
    if timing is not None:
        timing["serialize_ns"] += perf_counter_ns() - started
    return ct, bytes(out)


def prove(pub, secret, values, _open=None, *, timing=None):
    if len(values) != pub.d or len(secret) != 2:
        raise ValueError("维度错误")
    for x in values:
        bits(x)
    if not all(pub.group.eq(pub.group.dot(row, secret), k) for row, k in zip(pub.A, pub.K, strict=True)):
        raise ValueError("会话秘密与登记值不匹配")
    if timing is not None:
        timing.update(bases_ns=0, cipher_ns=0, serialize_ns=0)
    chunks = [prove_block(pub, secret, values, j, ix, _open, timing=timing)
              for j, ix in enumerate(pub.blocks())]
    return tuple(b"".join(parts) for parts in zip(*chunks, strict=True))


class Reader:
    def __init__(self, buf, group=ReferenceGroup):
        self.group = group
        self.buf = buf
        self.pos = 0

    def take(self, size):
        t = self.buf[self.pos : self.pos + size]
        if len(t) != size:
            raise ValueError("字段截断")
        self.pos += size
        return t

    def field(self):
        val = int.from_bytes(self.take(32), "big")
        if val >= P:
            raise ValueError("非规范标量")
        return val

    def point(self):
        return self.group.decode(self.take(48))


def length(mode, d, width):
    if d < 1 or width < 1 or mode not in MODES:
        raise ValueError("参数错误")
    if mode == "coord":
        return 1216 * d
    return (928 if mode == "joint" else 1120) * d + 96 * ((d + width - 1) // width)


def verify_block(pub, j, ix, cr, pr, _stars=None):
    g = pub.group
    U = pub.bases(ix)
    C = [cr.point() for _ in ix]
    B = [[pr.point() for _ in W] for _ in ix]
    digest = pub.statement(j, ix, U, C, B)
    e = pr.field()
    z = tuple(pr.field() for _ in range(2 + 2 * len(ix)))
    tgt = targets(pub, C, B)
    if _stars is not None:  # 仅在整包通过后供验证者复用，不接收外部群点。
        _stars.extend(tgt[3::2])
    T = tuple(g.sub(t, g.mul(y, e)) for t, y in zip(linear(pub, U, z), tgt, strict=True))
    pairs = []
    for n, b in enumerate(itertools.chain.from_iterable(B)):
        e0 = pr.field()
        e1 = (e - e0) % P if pub.mode == "joint" else pr.field()
        z0, z1 = pr.field(), pr.field()
        R0 = g.sub(g.mul(pub.J, z0), g.mul(b, e0))
        R1 = g.sub(g.mul(pub.J, z1), g.mul(g.sub(b, g.generator), e1))
        pair = (g.pt(R0), g.pt(R1))
        if pub.mode != "joint" and (e0 + e1) % P != fs("ct-bit-v1", digest, n, pair):
            return False
        pairs.append(pair)
    return e == challenge(pub, digest, T, pairs)


def verify(pub, ciphertexts, proofs, _stars=None):
    """验收整份密文及证明。pub 必须由验证方从已认证配置重建。"""
    try:
        if (
            type(ciphertexts) is not bytes
            or type(proofs) is not bytes
            or len(ciphertexts) != 48 * pub.d
            or len(proofs) != length(pub.mode, pub.d, pub.width)
        ):
            return False
        cr, pr = Reader(ciphertexts, pub.group), Reader(proofs, pub.group)
        for j, ix in enumerate(pub.blocks()):
            if not verify_block(pub, j, ix, cr, pr, _stars):
                return False
        return cr.pos == len(ciphertexts) and pr.pos == len(proofs)
    except (ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError):
        return False


def check(name, ok):
    if not ok:
        raise RuntimeError("FAIL " + name)
    print("PASS", name, flush=True)


def regression():
    all_values = (
        sum(a * b for a, b in zip(W, v)) - 31 for v in itertools.product((0, 1), repeat=M)
    )
    check("64 项编码覆盖整个区间", set(all_values) == set(range(-31, 32)))
    check(
        "63 个整数编码回代",
        all(x == sum(a * b for a, b in zip(W, bits(x))) - 31 for x in range(-31, 32)),
    )
    for x in (-32, 32):
        try:
            bits(x)
        except ValueError:
            check(f"客户端拒绝越界 {x}", True)
        else:
            check("越界", False)
    pub, sk = new_example(3, 2)
    c, p = prove(pub, sk, [-31, 0, 31])
    check("联合证明 B=2，末块 1 个坐标，含两端点和零", len(p) == 2976 and verify(pub, c, p))
    check("丢失末块", not verify(pub, c, p[:-1024]))
    check("重复附加一块", not verify(pub, c, p + p[-1024:]))
    check("坐标对调", not verify(pub, c[48:96] + c[:48] + c[96:], p))
    check("错误客户端", not verify(replace(pub, client=8), c, p))
    check("错误会话", not verify(replace(pub, aid=b"X" * 32), c, p))
    check("错误登记承诺", not verify(replace(pub, K=tuple(reversed(pub.K))), c, p))
    check("非规范标量", not verify(pub, c, p[:576] + scalar(P) + p[608:]))
    check("非规范群点", not verify(pub, b"\x00" * 48 + c[48:], p))
    check("位响应变更", not verify(pub, c, p[:-1] + bytes([p[-1] ^ 1])))
    check("线性响应变更", not verify(pub, c, p[:639] + bytes([p[639] ^ 1]) + p[640:]))
    check("块序号变化", not verify_block(pub, 1, range(2), Reader(c), Reader(p)))
    single, sk1 = new_example(1, 32)
    c1, p1 = prove(single, sk1, [7])
    check("单坐标短块", len(p1) == 1024 and verify(single, c1, p1))


def compare(d, modes):
    values = tuple((k * 17 % 63) - 31 for k in range(d))
    for mode in modes:
        pub, sk = new_example(d, 32, mode)
        c, p = prove(pub, sk, values)
        check(
            f"{mode} d={d} B={pub.width} ct={len(c)} proof={len(p)} bytes",
            len(p) == length(mode, d, pub.width) and verify(pub, c, p),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    regression()
    if not args.quick:
        compare(32, MODES)
    if args.extra:
        for dimension in (16, 160):
            compare(dimension, ("joint",))
