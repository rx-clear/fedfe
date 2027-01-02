"""Honest, full-participation SecAgg component on public integer inputs.

Reproduce the double-mask sum with library primitives in one process.
No network, consistency signatures or reconstruction of dropped private keys.
"""

import secrets

import numpy as np


def sum_honest(rows):
    from Crypto.Protocol.SecretSharing import Shamir
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    n = len(rows)
    d = len(rows[0])
    if (
        n != 5
        or any(len(row) != d for row in rows)
        or any(sum(abs(x) for x in col) >= 2**31 for col in zip(*rows))
    ):
        raise ValueError("SecAgg cohort or encoding")
    context = b"fedfe/accuracy/secagg/v1" + secrets.token_bytes(32)
    transport = [X25519PrivateKey.generate() for _ in rows]
    private = [X25519PrivateKey.generate() for _ in rows]
    public = [[key.public_key() for key in family] for family in (transport, private)]
    seeds = [secrets.token_bytes(16) for _ in rows]

    def kdf(key, purpose):
        return HKDF(hashes.SHA256(), 32, salt=context, info=purpose).derive(key)

    def stream(key):
        cipher = Cipher(algorithms.ChaCha20(key, bytes(16)), mode=None)
        return np.frombuffer(cipher.encryptor().update(bytes(d * 4)), dtype="<u4")

    # Count uploads of public keys, relayed encrypted shares, masked words and revealed seed shares.
    size = 64 * n
    inbox = [{} for _ in rows]
    for i, key in enumerate(private):
        secret = key.private_bytes_raw()
        shares = [Shamir.split(3, n, x) for x in (seeds[i], secret[:16], secret[16:])]
        for j in range(n):
            pieces = b"".join(part[j][1] for part in shares)
            if i == j:
                inbox[j][i] = pieces
                continue
            label = b"delivery" + bytes((i, j))
            tx = kdf(transport[i].exchange(public[0][j]), label)
            nonce = secrets.token_bytes(12)
            message = AESGCM(tx).encrypt(nonce, pieces, context + label)
            size += len(nonce) + len(message)
            rx = kdf(transport[j].exchange(public[0][i]), label)
            inbox[j][i] = AESGCM(rx).decrypt(nonce, message, context + label)

    total = np.zeros(d, dtype="<u4")
    for i, row in enumerate(rows):
        y = np.array(row, dtype=np.int64).astype("<u4")
        y += stream(kdf(seeds[i], b"self"))
        for j, peer in enumerate(public[1]):
            if i == j:
                continue
            mask = stream(kdf(private[i].exchange(peer), b"pair"))
            if i < j:
                y += mask
            else:
                y -= mask
        total += y
        size += y.nbytes
    # Since every client uploaded, reveal only the first slice (self-mask seed).
    for i in range(n):
        recovered = Shamir.combine([(j + 1, inbox[j][i][:16]) for j in range(3)])
        total -= stream(kdf(recovered, b"self"))
        size += 3 * 16
    return total.view("<i4").astype(np.int64), size
