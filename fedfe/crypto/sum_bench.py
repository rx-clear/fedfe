"""Experimental online sums for public benchmark inputs only. Not deployment protocols."""
from hashlib import sha256, shake_256
from math import exp, gcd, prod
from secrets import randbelow, token_bytes
import struct
import subprocess
from time import perf_counter_ns

from fedfe.analysis.analyse import check

MODES = ("NoEnc", "BatchCrypt-packed", "Masking", "HybridAlpha-encoded",
         "DCR-MCFE-reference", "Lepcat-packed")
WORD = 1 << 32
THRESHOLD = 3


def parameters():
    """One-time lab setup, excluded from online measurements. Discard DCR factors."""
    from phe.paillier import generate_paillier_keypair

    def safe_prime():
        return int(subprocess.check_output(["openssl", "prime", "-generate", "-safe", "-bits", "1024"]))

    p, q = safe_prime(), safe_prime()
    while p == q or (p*q).bit_length() != 2048:
        q = safe_prime()
    return p*q, generate_paillier_keypair(n_length=2048)


def pack(rows, weights, modulus):
    """Offset signed inputs by public per-site bounds. No carry can cross a slot."""
    total = 31 * sum(weights)
    bits = (2*total).bit_length()
    width = (modulus.bit_length()-1) // bits
    check(width > 0, "Modulus is too small")
    values = []
    for row, w in zip(rows, weights, strict=True):
        check(all(abs(x) <= 31*w for x in row), "Input outside the declared quantization range")
        values.append([sum((x+31*w) << (j*bits) for j, x in enumerate(row[i:i+width]))
                       for i in range(0, len(row), width)])

    def unpack(blocks):
        result = []
        for block in blocks:
            k = min(width, len(rows[0])-len(result))
            check(k > 0 and 0 <= block < (1 << (bits*k)), "Unexpected packed output")
            for j in range(k):
                value = ((block >> (bits*j)) & ((1 << bits)-1)) - total
                check(abs(value) <= total, "Aggregate out of range")
                result.append(value)
        check(len(result) == len(rows[0]), "Missing packed coordinates")
        return tuple(result)

    return values, unpack


def batchcrypt(rows, weights, keys):
    """BatchCrypt-style Paillier packing with the shared no-clipping integer encoder."""
    pub, priv = keys
    blocks, unpack = pack(rows, weights, pub.n)
    uploads = [[pub.raw_encrypt(x) for x in row] for row in blocks]
    sums = [priv.raw_decrypt(prod(col) % pub.nsquare) for col in zip(*uploads, strict=True)]
    return unpack(sums), len(rows)*len(sums)*512


def split(secret, count):
    from Crypto.Protocol.SecretSharing import Shamir
    parts = [Shamir.split(THRESHOLD, count, secret[i:i+16]) for i in range(0, len(secret), 16)]
    return [b"".join(piece for _, piece in shares) for shares in zip(*parts, strict=True)]


def combine(shares):
    from Crypto.Protocol.SecretSharing import Shamir
    check(len(shares) >= THRESHOLD, "Insufficient responses")
    return b"".join(Shamir.combine([(i, part[j:j+16]) for i, part in shares[:THRESHOLD]])
                    for j in range(0, len(shares[0][1]), 16))


class Cohort:
    """One fixed roster. The optional PF study distributes personal mask seeds only."""
    def __init__(self, count, *, release_context=None):
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

        self.ids = range(count)
        self.tag = token_bytes(32)
        if release_context is not None:
            self.tag = sha256(b"PF/context/v1"+self.tag+release_context).digest()
        self.signers = [Ed25519PrivateKey.generate() for _ in self.ids]
        mask = [X25519PrivateKey.generate() for _ in self.ids]
        channel = [X25519PrivateKey.generate() for _ in self.ids]
        self.noise = [token_bytes(32) for _ in self.ids]
        addresses = [mask[i].public_key().public_bytes_raw()+channel[i].public_key().public_bytes_raw()
                     for i in self.ids]
        self.agree(b"roster-and-unit-weights"+b"".join(addresses))
        self.pairs, self.mail, self.inbox = {}, {}, {}
        for i in self.ids:
            for j in self.ids:
                if i == j:
                    continue
                self.pairs[i, j] = mask[i].exchange(mask[j].public_key())
                shared = channel[i].exchange(channel[j].public_key())
                self.mail[i, j] = ChaCha20Poly1305(sha256(self.tag+shared+bytes([i, j])).digest())
                self.inbox[i, j] = ChaCha20Poly1305(sha256(self.tag+shared+bytes([j, i])).digest())
        self.packets = {}
        for i in self.ids:
            secret = self.noise[i] if release_context is not None else mask[i].private_bytes_raw()+self.noise[i]
            pieces = split(secret, count-1)
            for k, j in enumerate(j for j in self.ids if j != i):
                payload = bytes([k+1])+pieces[k]
                aad = self.tag+bytes([i, j])
                self.packets[i, j] = self.mail[i, j].encrypt(bytes(12), payload, aad)

    def agree(self, message):
        data = self.tag + message
        signatures = [key.sign(data) for key in self.signers]
        for i in self.ids:
            for j in self.ids:
                if i != j:
                    self.signers[j].public_key().verify(signatures[j], data)

    def reveal(self):
        """Reconstruct only personal mask seeds from the authenticated share messages."""
        self.agree(b"submitted"+bytes(self.ids))
        seeds = []
        for i in self.ids:
            shares = []
            for j in self.ids:
                if i != j:
                    aad = self.tag+bytes([i, j])
                    raw = self.inbox[j, i].decrypt(bytes(12), self.packets[i, j], aad)
                    shares.append((raw[0], raw[33:]))
            seeds.append(combine(shares))
        return seeds

    def pair_mask(self, i, label, size, n):
        total = [0]*size
        width = (n.bit_length()+127+7)//8
        for j in self.ids:
            if i != j:
                raw = shake_256(self.tag+label+self.pairs[i, j]).digest(width*size)
                for k in range(size):
                    v = int.from_bytes(raw[width*k:width*(k+1)], "big") % n
                    total[k] += v if i < j else -v
        return total


def words(rows, masked):
    count, dim = len(rows), len(rows[0])
    fmt = struct.Struct(f"<{dim}I")
    group = Cohort(count) if masked else None
    uploads = []
    for i, row in enumerate(rows):
        if group:
            masks = group.pair_mask(i, b"vector", dim, WORD)
            personal = fmt.unpack(shake_256(group.tag+group.noise[i]).digest(fmt.size))
            row = [a+b+c for a, b, c in zip(row, masks, personal, strict=True)]
        uploads.append(fmt.pack(*(v % WORD for v in row)))
    total = list(map(sum, zip(*(fmt.unpack(x) for x in uploads), strict=True)))
    if group:
        for seed in group.reveal():
            mask = fmt.unpack(shake_256(group.tag+seed).digest(fmt.size))
            total = [x-y for x, y in zip(total, mask, strict=True)]
    return tuple((v+WORD//2) % WORD-WORD//2 for v in total), count*fmt.size


def sample_exponent(n):
    """Finite-precision, truncated normal sampler for this arithmetic benchmark."""
    bits = (5*n.bit_length()+1)//2+5
    radius = 12 << bits
    while True:
        x = randbelow(2*radius+1)-radius
        if x and randbelow(1 << 53) < (1 << 53)*exp(-0.5*(x / (1 << bits))**2):
            return x


def dcr(rows, weights, n, decentralized, *, release=None):
    """Packed unit-weight DCR sum, with either a central key issuer or distributed shares."""
    from gmpy2 import powmod_sec

    blocks, unpack = pack(rows, weights, n)
    count, dim = len(rows), len(blocks[0])
    check(decentralized or release is None, "Release requires the decentralized component")
    context = release.context if release is not None else None
    group = Cohort(count, release_context=context) if decentralized else None
    tag = group.tag if group else token_bytes(32)
    square = n*n

    def base(label):
        v = int.from_bytes(shake_256(tag+label).digest(544), "big") % square
        check(gcd(v, square) == 1, "Invalid encoding base")
        return v

    def power(h, s):
        return int(powmod_sec(h if s > 0 else pow(h, -1, square), abs(s), square)) if s else 1

    secrets = [sample_exponent(n) for _ in rows]
    encrypted, parts = [], []
    bases = [base(bytes([j])) for j in range(1 if group else dim)]
    for i, values in enumerate(blocks):
        if group:
            pads = group.pair_mask(i, b"packed", dim, n)
            values = [x+v for x, v in zip(values, pads, strict=True)]
            pad, = group.pair_mask(i, b"function", 1, 1 << 5280)
            personal = int.from_bytes(shake_256(tag+b"private"+group.noise[i]).digest(660), "big")
            parts.append(secrets[i]+pad+personal)
        powers = [power(h, secrets[i]) for h in bases]
        encrypted.append([((1+(x % n)*n)*powers[0 if group else j]) % square
                          for j, x in enumerate(values)])
    if group:
        seeds = group.reveal() if release is None else release.collect(group, encrypted, parts)
        if seeds is None:
            return None, count*dim*512
        check(len(seeds) == count, "Missing personal mask seeds")
        private_sum = sum(int.from_bytes(shake_256(tag+b"private"+seed).digest(660), "big")
                          for seed in seeds)
        function_key = sum(parts)-private_sum
    else:
        function_key = sum(secrets)
    corrections = [power(h, -function_key) for h in bases]
    totals = []
    for j, column in enumerate(zip(*encrypted, strict=True)):
        element = (prod(column)*corrections[0 if group else j]) % square
        value, remainder = divmod(element-1, n)
        check(remainder == 0, "DCR result is not an encoded integer")
        totals.append(value)
    return unpack(totals), count*dim*512


def point(scalar):
    from nacl.bindings import crypto_scalarmult_ed25519_base_noclamp as base
    return base((scalar % ORDER).to_bytes(32, "little")) if scalar % ORDER else IDENTITY


ORDER = 2**252 + 27742317777372353535851937790883648493
IDENTITY = b"\x01"+bytes(31)


def hybrid_encoded(rows):
    """HybridAlpha §2.3 additive group instantiation. Return encoded sums only."""
    from nacl.bindings import (crypto_core_ed25519_add as add, crypto_core_ed25519_sub as sub,
                               crypto_scalarmult_ed25519_noclamp as times)

    def scale(k, elem):
        return times((k % ORDER).to_bytes(32, "little"), elem) if k % ORDER and elem != IDENTITY else IDENTITY

    def random_scalar():
        return randbelow(ORDER-1)+1

    results = []
    for col in zip(*rows, strict=True):
        a = random_scalar()
        a_public = point(a)
        # Unit aggregation weights, as inputs have already been weighted by sample count.
        private = [(random_scalar(), random_scalar(), random_scalar()) for _ in col]
        public = [(point(w0+a*w1), u) for w0, w1, u in private]
        messages = []
        for value, (w, u) in zip(col, public, strict=True):
            r = random_scalar()
            messages.append((point(r), scale(r, a_public), add(point(value+u), scale(r, w))))
        functional = [(w0, w1) for w0, w1, _ in private]
        z = sum(u for _, _, u in private)
        result = IDENTITY
        for (t0, t1, c), (d0, d1) in zip(messages, functional, strict=True):
            result = add(result, sub(c, add(scale(d0, t0), scale(d1, t1))))
        results.append(sub(result, point(z)))
    return tuple(results), len(rows)*len(results)*3*32


def aggregate(mode, rows, weights, setup):
    """Run one component on preweighted, checked integer inputs."""
    check(mode in MODES, "Unknown component")
    if mode in ("Masking", "NoEnc"):
        return words(rows, mode == "Masking")
    elif mode == "BatchCrypt-packed":
        return batchcrypt(rows, weights, setup[1])
    elif mode == "HybridAlpha-encoded":
        return hybrid_encoded(rows)
    else:
        return dcr(rows, weights, setup[0], mode == "Lepcat-packed")


def measure(mode, rows, weights, setup):
    """Time online code. Verify the output independently, outside the timed interval."""
    check(mode in MODES and 4 <= len(rows) == len(weights) <= 5, "Mode or cohort mismatch")
    expected = tuple(map(sum, zip(*rows, strict=True)))
    check(len(expected) in (16, 160) and sum(weights)*31 < WORD//2, "Shape or range mismatch")
    start = perf_counter_ns()
    actual, size = aggregate(mode, rows, weights, setup)
    elapsed = perf_counter_ns()-start
    if mode == "HybridAlpha-encoded":
        expected = tuple(map(point, expected))
    check(actual == expected, f"{mode}: unequal output")
    return elapsed, size
