"""Recipient views of an ordered encrypted-share manifest.

Use the protocol's existing typed SHA-256 digest. The sender signs its root
together with the registration digest. Each view contains the expected packet
digest followed by the siblings needed to reconstruct that same root. Keeping
the digest in the view also covers delayed delivery and subsequent retransmits.
"""
from fedfe.sources import crypto_modules

_protocol, _ = crypto_modules()
digest, require = _protocol.digest, _protocol.require
WIDTH = 32
SIGNATURE = "share-manifest-root-v1"


def recipients(roster, origin):
    return [j for j in roster if j != origin]


def _leaf(origin, recipient, packet_digest):
    return digest("share-leaf-v1", origin, recipient, packet_digest)


def _parent(left, right):
    return digest("share-node-v1", left, right)


def build(roster, origin, packets):
    """Build one ordered tree. A lone last node advances unchanged to the next level."""
    targets = recipients(roster, origin)
    require(origin in roster and targets and [j for j, _ in packets] == targets, "Packet roster")
    require(all(type(data) is bytes and len(data) == 188 for _, data in packets), "Packet size")
    views = {j: digest(data) for j, data in packets}
    level = [_leaf(origin, j, views[j]) for j in targets]
    shift = 0
    while len(level) > 1:
        for index, j in enumerate(targets):
            sibling = (index >> shift) ^ 1
            if sibling < len(level):
                views[j] += level[sibling]
        level = [_parent(level[k], level[k+1]) if k+1 < len(level) else level[k]
                 for k in range(0, len(level), 2)]
        shift += 1
    return level[0], views


def open_view(roster, origin, recipient, view):
    """Recover the root and packet digest. The caller must verify the root signature."""
    targets = recipients(roster, origin)
    require(origin in roster and recipient in targets, "View recipient")
    require(type(view) is bytes and len(view) >= WIDTH, "View encoding")
    packet_digest = view[:WIDTH]
    value = _leaf(origin, recipient, packet_digest)
    index, count, offset = targets.index(recipient), len(targets), WIDTH
    while count > 1:
        if (index ^ 1) < count:
            other = view[offset:offset+WIDTH]
            require(len(other) == WIDTH, "Missing sibling")
            value = _parent(other, value) if index & 1 else _parent(value, other)
            offset += WIDTH
        index, count = index // 2, (count + 1) // 2
    require(offset == len(view), "Unexpected sibling")
    return value, packet_digest


def distribute(roster, uploaded):
    """Reconstruct the roots from the actual encrypted packets before checking signatures."""
    directory, views = [], {j: [] for j in roster}
    for i, ((keys, commitments, signature), packets) in zip(roster, uploaded, strict=True):
        root, paths = build(roster, i, packets)
        directory.append([keys, commitments, root, signature])
        for j, path in paths.items():
            views[j].append([keys, commitments, path, signature])
    return directory, views


def restore(roster, recipient, own, rows):
    """Reinsert the client's locally held row. All parties must agree on the signed roots."""
    directory, expected = [], {}
    require(len(rows) == len(roster)-1, "Recipient directory length")
    others = iter(rows)
    for i in roster:
        if i == recipient:
            directory.append(own)
            continue
        keys, commitments, view, signature = next(others)
        root, expected[i] = open_view(roster, i, recipient, view)
        directory.append([keys, commitments, root, signature])
    return directory, expected
