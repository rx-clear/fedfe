"""Routing, application framing and independent checks of the communication experiment."""

from copy import deepcopy
from hashlib import sha256
from itertools import product
import unittest

from experiments.delivery import MODES, grid, name
from experiments.cohort_inputs import TASKS, SIZES
from fedfe.analysis.cohort import verify_inputs
from fedfe.analysis.delivery import compare, depth, record, sizes, summarize
from fedfe.crypto.distribution import Distribution, included, leaf, tree
from tests import test_cohort


class DirectoryTests(unittest.TestCase):
    def test_odd_and_even_paths(self):
        leaves = [sha256(bytes([i])).digest() for i in range(50)]
        for n in range(1, 51):
            level = leaves[:n]
            root, paths = tree(level)
            while len(level) > 1:
                level = [sha256(b"\x01" + a + b).digest() for a, b in zip(level[::2], level[1::2])] + (
                    [level[-1]] if len(level) % 2 else []
                )
            self.assertEqual(root, level[0])
            for j, path in enumerate(paths):
                self.assertEqual(len(path), depth(j, n))
                self.assertTrue(included(leaves[j], j, n, path, root))
                self.assertFalse(included(leaves[j], j, n, path + (bytes(32),), root))
                if n > 1:
                    self.assertFalse(included(leaves[j], j, n, path[:-1], root))
                    self.assertFalse(included(leaves[j], (j + 1) % n, n, path, root))
        for wrong in (-1, 50, "0", True):
            self.assertFalse(included(leaves[0], wrong, 50, paths[0], root))
        with self.assertRaises(ValueError):
            tree([])

    def test_packet_context_and_destination(self):
        cfg = Distribution("both", ("BreastMNIST", 101, 1))
        selected = cfg.holders(tuple(range(1, 11)), 1, 1)
        self.assertEqual(selected, (1, 2, 3, 9, 10))
        sender, recipient = 4, 9
        cache = {(sender, j): bytes([j]) * 188 for j in selected}
        packet = cache[sender, recipient]
        root, paths = cfg.directory(b"reg", sender, selected, cache, None)

        def accepted(reg=b"reg", who=recipient, body=packet, branches=paths):
            return cfg.accepts(reg, sender, who, selected, body, root, branches, None)

        self.assertTrue(accepted())
        self.assertFalse(accepted(who=sender))
        self.assertFalse(accepted(who=5))
        self.assertFalse(accepted(who=3))
        self.assertFalse(accepted(reg=b"other"))
        self.assertFalse(accepted(body=b"different"))
        self.assertFalse(accepted(branches={}))
        self.assertNotEqual(
            leaf(b"reg", sender, recipient, packet), leaf(b"reg", recipient, sender, packet)
        )

    def test_minimum_and_routing_errors(self):
        from fedfe.crypto.protocol import repair_plan

        self.assertIsNone(repair_plan({1: (), 3: ()}, 3))
        self.assertEqual(repair_plan({1: (), 3: (), 9: ()}, 3), [])
        for invalid in ((1, 2), (1, 1, 2), (2, 1, 2, 5, 6)):
            with self.assertRaises(ValueError):
                Distribution("holders", ("test",)).holders(invalid, 1, 1)
        with self.assertRaises(ValueError):
            Distribution("invalid", ())


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = verify_inputs()
        cls.control = test_cohort.CohortTests()
        cls.control.source = cls.source

    def fixture(self, mode, n=10):
        raw = dict(self.control.fixture(n), mode=mode)
        r = raw["attempts"][0]
        case = self.source["BreastMNIST", n]
        if mode != "original":
            r.update(sizes(mode, case, 1, r["participants"], case["weights"], 1))
            r["responses"] = [i for i in r["holders"] if i != n]
            r["sealed_share_B"] = 188 * r["packet_count"]
        return raw

    def check(self, raw):
        return record(raw, self.source["BreastMNIST", raw["n"]], 1, raw["mode"], set())

    def test_grid_and_reference(self):
        for typ, expected in [("first", 40), ("all", 60), ("none", 30)]:
            jobs = grid(dict(repeat=1, controls=typ, datasets=TASKS, sizes=SIZES))
            self.assertEqual(len({name(job) for job in jobs}), expected)
            for ds, n, trial, mode in jobs:
                if mode == "original":
                    continue
                case = self.source[ds, n]
                ids = list(range(1, n + 1))
                result = sizes(mode, case, trial, ids, case["weights"], 1)
                self.assertEqual(
                    result["holders"], list(Distribution(mode, (ds, 101, trial)).holders(ids, 1, 1))
                )
                self.assertEqual(result["packet_count"], (n - 1) * (n if mode == "tree" else 5))
        # Control sizes from the cached estimator must stay unchanged across modes.
        for n, expected in [
            (5, [106807, 104857, 106807, 104857]),
            (50, [7346450, 3422750, 2446060, 2101885]),
        ]:
            for _ in range(2):
                self.assertEqual([self.check(self.fixture(m, n))["selected_B"] for m in MODES], expected)

    def test_paired_results(self):
        rows = [self.check(self.fixture(m, n)) for n, m in product(SIZES, MODES)]
        groups = summarize(compare(rows))
        self.assertEqual(len(groups), 15)
        r = next(r for r in groups if r["mode"] == "both" and r["n"] == 50)
        self.assertEqual((r["paths_B"], r["min_responses"], r["share_packets"]), (20000, 5, 245))
        for r in rows:
            self.assertEqual(
                r["selected_B"],
                sum(
                    r[k]
                    for k in (
                        "upload_up_B",
                        "sealed_both_B",
                        "directory_digest_down_B",
                        "other_B",
                        "paths_B",
                    )
                ),
            )
        a = self.check(self.fixture("both", 10))
        self.assertEqual((a["accepted"], a["responses"], a["spare"]), (9, 4, 1))
        self.assertEqual(a["responder_ids"], "1 2 3 9")

    def test_invalid_logs(self):
        raw = self.fixture("both")
        for k, v in [
            ("holders", [1, 2, 3, 4, 5]),
            ("responses", [1, 2, 3, 9, 10]),
            ("responses", [1, 2]),
            ("deposit_up_B", 0),
            ("packet_count", 90),
            ("paths_B", 0),
            ("hash_down_B", 0),
            ("sealed_share_B", 90 * 188),
        ]:
            bad = deepcopy(raw)
            bad["attempts"][0][k] = v
            with self.subTest(k), self.assertRaises(ValueError):
                self.check(bad)
        with self.assertRaises(ValueError):
            self.check(dict(raw, mode="original"))
