"""Check recipient indexing, signed manifests, retransmit accounting and archived pairs."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import msgpack

from fedfe.analysis.directory import audit, compare
from fedfe.analysis.directory_size import component_sizes
from fedfe.analysis.multiclient import read_csv
from fedfe.analysis.multiclient_plot import draw_directory
from fedfe.paths import RESULTS, ROOT
from fedfe.recovery import manifest, session


def packets(roster, origin):
    return [[j, bytes((origin, j)) * 94] for j in roster if j != origin]


def size(item):
    return len(msgpack.packb(item, use_bin_type=True))


class ManifestTests(unittest.TestCase):
    def test_all_paths_and_serialized_sizes(self):
        for n in (5, 10, 20):
            roster = tuple(range(1, n+1))
            keys, commitments, signature = [bytes(48)] * 2, [bytes(48)] * 3, bytes(64)
            uploads = [([keys, commitments, signature], packets(roster, i)) for i in roster]
            directory, views = manifest.distribute(roster, uploads)
            full = []
            for i in roster:
                own = directory[i-1]
                rows, expected = manifest.restore(roster, i, own, views[i])
                self.assertEqual(rows, directory)
                self.assertEqual(set(expected), set(roster) - {i})
                for j, packet_digest in expected.items():
                    self.assertEqual(packet_digest, session.digest(bytes((j, i)) * 94))
                listed = [[j, session.digest(data)] for j, data in packets(roster, i)]
                full.append([keys, commitments, listed, signature])
            for compact in (False, True):
                sizes = component_sizes(n, compact, 0)
                down = views.values() if compact else [full] * n
                self.assertEqual(sizes["directory_down_app_B"], sum(map(size, down)))
                self.assertEqual(sizes["directory_up_app_B"],
                                 sum(size(row) for row, _ in uploads) if compact else sum(map(size, full)))
                self.assertEqual(sizes["packets_up_app_B"], sum(size(p) for _, p in uploads))
                self.assertEqual(component_sizes(n, compact, 1)["packets_down_app_B"],
                                 sizes["packets_down_app_B"] - 192)

    def test_shape_and_recipient_checks(self):
        roster = tuple(range(1, 11))
        sent = packets(roster, 2)
        root, paths = manifest.build(roster, 2, sent)
        for bad in (sent[:-1], sent[::-1], sent[:1] + sent, [[1, b"short"]] + sent[1:]):
            with self.assertRaises(ValueError):
                manifest.build(roster, 2, bad)
        for invalid in (None, b"", paths[1][:-1], paths[1] + bytes(32)):
            with self.assertRaises(ValueError):
                manifest.open_view(roster, 2, 1, invalid)
        self.assertNotEqual(manifest.open_view(roster, 2, 3, paths[1])[0], root)
        with self.assertRaises(ValueError):
            manifest.restore(roster, 1, None, [])

    def test_registration_signature_and_agreement(self):
        roster = session.P.U
        config = b"test configuration"
        public, uploads = {}, []
        keys = [session.enc1(session.P.G1)] * 2
        comm = [session.enc1(session.P.G1)] * 3
        for i in roster:
            secret = Ed25519PrivateKey.generate()
            public[i] = secret.public_key()
            reg = session.digest("reg", config, i, tuple(map(session.dec1, keys)),
                                 tuple(map(session.dec1, comm)))
            sent = packets(roster, i)
            root, _ = manifest.build(roster, i, sent)
            stamp = session.signed(secret, manifest.SIGNATURE, reg, roster, root)
            uploads.append(([keys, comm, stamp], sent))
        directory, views = manifest.distribute(roster, uploads)
        gamma = session.declare(directory, config, public, compact=True)[-1]
        for j in roster:
            peer, _ = manifest.restore(roster, j, directory[j-1], views[j])
            self.assertEqual(session.declare(peer, config, public, compact=True)[-1], gamma)
        with self.assertRaisesRegex(ValueError, "root signature"):
            session.declare(directory, b"other configuration", public, compact=True)
        view = views[1][0]
        view[2] = bytes([view[2][0] ^ 1]) + view[2][1:]
        altered, _ = manifest.restore(roster, 1, directory[0], views[1])
        with self.assertRaisesRegex(ValueError, "root signature"):
            session.declare(altered, config, public, compact=True)
        uploads[0][1][0][1] = bytes(188)
        changed, _ = manifest.distribute(roster, uploads)
        with self.assertRaisesRegex(ValueError, "root signature"):
            session.declare(changed, config, public, compact=True)


class DirectoryAuditTests(unittest.TestCase):
    def test_standalone_pairs(self):
        run = subprocess.run([sys.executable, "-S", "-m", "fedfe", "audit-directory"],
                             cwd=ROOT, text=True, capture_output=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("7 pairs", run.stdout)
        rows = audit(RESULTS / "directory")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "comparison.svg"
            draw_directory(rows, path)
            self.assertEqual(path.read_bytes(), (RESULTS / "directory" / "comparison.svg").read_bytes())
        self.assertTrue(all(r["saved_B"] > 0 and r["max_abs_error"] == 0 for r in rows))
        self.assertEqual([r["saved_B"] for r in rows[:6:2]], [r["saved_B"] for r in rows[1:6:2]])

    def test_reject_mismatched_pairs_and_corrupt_lengths(self):
        with tempfile.TemporaryDirectory() as tmp:
            compact = Path(tmp) / "compact"
            full = RESULTS / "multiclient"
            shutil.copytree(RESULTS / "directory", compact)
            with self.assertRaises(ValueError):
                compare(compact, full)
            path = compact / "20" / "rounds.csv"
            rows = read_csv(path)
            for key, value in (("manifest_down_app_B", "1"), ("directory", "full"),
                               ("packets_up_app_B", "0"), ("directory_down_app_B", "1000")):
                with self.subTest(key=key):
                    with path.open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows([{**rows[0], key: value}, rows[1]])
                    with self.assertRaises(ValueError):
                        compare(full, compact)
