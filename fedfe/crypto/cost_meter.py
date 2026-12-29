"""Optional measurement of selected framed messages. Never persist message contents."""
from time import perf_counter_ns

import msgpack
from py_ecc.bls.point_compression import compress_G1, compress_G2


def framed(obj):
    """Use the same MessagePack payload and four-byte prefix as recovery.wire."""
    return 4 + len(msgpack.packb(obj, use_bin_type=True))


def enc1(point):
    return int(compress_G1(point)).to_bytes(48,'big')


def enc2(point):
    return b''.join(int(n).to_bytes(48,'big') for n in compress_G2(point))


def payload_sizes(votes, keys, commitments, manifest, stamps, cache, packages, cert, ready):
    """Measure the application framing for weight, deposit, upload and two broadcasts.

    The protocol is a local simulation. Count actual fields serialized for the
    documented format, not TLS, transport bytes, complete traffic or retransmits.
    """
    ids = tuple(packages)
    if ids != tuple(keys) or len(votes)!=len(ids):
        raise ValueError('Cost fixtures expect a full batch from the current roster')
    dirs, deposits, payloads = [], [], []
    for i in ids:
        entry = [list(map(enc1,keys[i])),list(map(enc1,commitments[i])),manifest[i],stamps[i]]
        dirs.append(entry)
        deposits.append([entry, [[j,cache[i,j]] for j in ids if j!=i]])
        body, signature = packages[i]
        _, _, sender, ctproof, partial, pi = body
        if sender != i:
            raise ValueError('Wrong sender')
        nums = [int(v).to_bytes(32,'big') for v in (pi[0],*pi[1])]
        payloads.append([ctproof, list(map(enc2,partial)),nums,signature])
    return dict(ct_B=sum(len(pkg[0][0]) for pkg in payloads),
                proof_B=sum(len(pkg[0][1]) for pkg in payloads),
                sealed_share_B=sum(map(len,cache.values())),
                vote_up_B=sum(map(framed,votes)), deposit_up_B=sum(map(framed,deposits)),
                upload_up_B=sum(map(framed,payloads)),
                vote_down_B=len(ids)*framed([votes,cert]),
                deposit_down_B=sum(framed([dirs,ready,[[i,cache[i,j]] for i in ids if i!=j]])
                                   for j in ids))


class Meter:
    """Separate non-protocol assertions and measurement overhead from elapsed work."""
    def __init__(self):
        self.data = dict(authentication_ns=0,proof_check_ns=0,accept_ns=0,review_ns=0,
                         keycheck_ns=0,decode_ns=0,recover_ns=0,terminal_ns=0,upload_ns=0,
                         preflight_ns=0,guard_ns=0,accounting_ns=0)
        self.cursor = perf_counter_ns()

    def mark(self, key):
        now = perf_counter_ns()
        self.data[key] += now-self.cursor
        self.cursor = now


def elapsed_ns(record):
    return sum(record[k] for k in ('preflight_ns','upload_ns','authentication_ns','proof_check_ns',
                                    'review_ns','accept_ns','recover_ns','keycheck_ns','decode_ns','terminal_ns'))
