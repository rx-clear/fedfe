"""Opt-in pyblst adapter for the bundled block proof, using the same wire transcript."""
from pyblst import BlstP1Element as Point

from fedfe.crypto import block_proof as ref


class NativeGroup:
    generator = Point.uncompress(ref.pt(ref.G1))
    add = staticmethod(lambda a, b: a + b)
    sub = staticmethod(lambda a, b: a + (-b))
    eq = staticmethod(lambda a, b: a == b)
    pt = staticmethod(lambda a: a.compress())

    @staticmethod
    def mul(point, scalar):
        return point.scalar_mul(scalar % ref.P)

    @staticmethod
    def dot(row, scalars):
        return NativeGroup.mul(row[0], scalars[0]) + NativeGroup.mul(row[1], scalars[1])

    @staticmethod
    def base(*args):
        value = Point.hash_to_group(ref.enc(args), ref.DST)
        if value == Point():
            raise ValueError("Identity base")
        return value

    @staticmethod
    def decode(raw):
        # pyblst 0.3.15 uncompress calls blst_p1_in_g1 in addition to curve decoding.
        point = Point.uncompress(raw)
        if point.compress() != raw:
            raise ValueError("Noncanonical G1 encoding")
        return point


class NativePublic(ref.Public):
    group = NativeGroup


def convert(pub):
    """Convert trusted, locally constructed statements. Never accept public keys from proof bytes."""
    def point(q):
        return NativeGroup.decode(ref.pt(q))

    return NativePublic(pub.mode, pub.d, pub.width, pub.system, pub.aid, pub.ready, pub.client,
                        tuple(tuple(map(point, row)) for row in pub.A), tuple(map(point, pub.K)), point(pub.J))


def prove(pub, secret, values):
    return ref.prove(convert(pub), secret, values)


def verify(pub, ciphertexts, proofs):
    try:
        return ref.verify(convert(pub), ciphertexts, proofs)
    except (ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError):
        return False
