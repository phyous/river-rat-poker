"""Synthetic checks only, never open a study data file."""
import importlib.util
import io
import itertools
import json
import math
from pathlib import Path
import random
import unittest
from unittest.mock import patch
import numpy as np

spec = importlib.util.spec_from_file_location("population_grade", Path(__file__).with_name("grade.py"))
grade = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grade)

SMALL = {"River": (11, 4), "Lynx": (12, 4), "Ovb": (13, 4)}


def category(a, b):
    lo, hi = sorted((a//4, b//4))
    return 13*hi+lo if a % 4 == b % 4 else 13*lo+hi


CLS = [category(a, b) for b in range(52) for a in range(b)]
SIZE = np.array([CLS.count(c) for c in range(169)])


def sample():
    rows = []
    forecasts = []
    base = (SIZE / 1326).tolist()
    policy = dict(pos=0, pre="ck", base=[v * 1.00001 for v in base], cls=CLS)
    for name, (seed, pairs) in SMALL.items():
        q = SIZE.copy()
        for pair in range(pairs):
            draw = random.Random(f"river-rnad-v1/{seed}/{pair}/cards").sample(range(52), 9)
            ids = [4*(x % 13) + x//13 for x in draw]
            hero, foe = sorted(ids[:2]), sorted(ids[2:4])
            q[category(*foe)] = 2 * SIZE[category(*foe)]
            rows.append(dict(opponent=name, pair=pair, pos=0, pre="ck",
                             live=True, hero=hero, foe=foe))
            rows.append(dict(opponent=name, pair=pair, pos=1, pre="b20000c" if pair else "f",
                             live=False, hero=foe, foe=hero))
        forecasts.append(dict(opponent=name, pos=0, pre="ck", training=sorted(set(SMALL)-{name}),
                              cls=CLS, base=base, pooled=(q/q.sum()).tolist()))
    return rows, [policy], forecasts


class Scoring(unittest.TestCase):
    def setUp(self):
        self.rows, self.policies, self.forecasts = sample()
        schedule = patch.object(grade, "SCHEDULE", SMALL)
        schedule.start()
        self.addCleanup(schedule.stop)

    def report(self):
        files = {"rows.jsonl": self.rows, "policies.jsonl": self.policies,
                 "forecast.jsonl": self.forecasts}
        def fake_open(path):
            return io.StringIO("".join(json.dumps(r)+"\n" for r in files[path.name]))
        with patch.object(Path, "open", fake_open):
            return grade.report(Path("synthetic"))

    def test_uniform_and_brute_force(self):
        # Independently enumerate rank-major pairs lexicographically and
        # sum only legal holdings. Include paired ranks and suit collisions.
        weights = np.arange(1., 170.)**2
        hand_weights = weights[CLS] / SIZE[CLS]
        q = np.stack((np.ones(1326)/1326, hand_weights / weights.sum()))
        for hero, foe in [([0, 1], [2, 3]), ([2, 51], [10, 50]), ([3, 14], [27, 41])]:
            uniform, actual = grade.logp(q, hero, foe)
            self.assertAlmostEqual(uniform, -math.log(1225))
            available = sorted(set(range(52)) - set(hero))
            grouped = [category(*hand) for hand in itertools.combinations(available, 2)]
            z = math.fsum(weights[k]/SIZE[k] for k in grouped)
            slot = category(*foe)
            self.assertAlmostEqual(actual, math.log(weights[slot]/SIZE[slot]/z))
        with self.assertRaises(ValueError):
            grade.logp(q, [1, 2], [2, 3])

    def test_paired_se_intervals_and_influence(self):
        r = grade.paired([4., -2., -1., -1.])
        se = math.sqrt(22/12)
        self.assertEqual(r["mean"], 0.)
        self.assertAlmostEqual(r["se"], se)
        self.assertEqual(r["interval"], [-2.393980*se, 2.393980*se])
        self.assertEqual(r["nominal_interval"], [-1.959964*se, 1.959964*se])
        self.assertEqual(r["influence"]["pair"], 0)
        self.assertAlmostEqual(r["influence"]["max_squared_share"], 16/22)
        self.assertEqual(r["influence"]["leave_one_out_range"], [-4/3, 2/3])
        self.assertIsNone(grade.paired([1., 1.])["influence"]["max_squared_share"])

    def test_all_pairs_and_common_gate(self):
        r = self.report()
        json.dumps(r, allow_nan=False)
        self.assertTrue(r["common_gain"])
        for name in SMALL:
            out = r[name]
            self.assertEqual((out["pairs"], out["legs"], out["live"]), (4, 8, 4))
            self.assertEqual((out["changed"], out["changed_forecasts"]), (4, 1))
            self.assertEqual([s["legs"] for s in out["by_half"]], [4, 4])
            self.assertEqual([s["live"] for s in out["by_seat"]], [4, 0])
            self.assertIsNone(out["by_seat"][1]["conditional"]["base"])
            self.assertAlmostEqual(out["conditional"]["base"], -math.log(1225))
            self.assertAlmostEqual(out["conditional"]["pooled_minus_base"], 2*out["mean"])
            self.assertAlmostEqual(out["unconditional"]["pooled_minus_base"], out["mean"])
            self.assertGreater(out["interval"][0], 0)
        self.forecasts[-1]["pooled"] = self.forecasts[-1]["base"]
        r = self.report()
        self.assertFalse(r["common_gain"])
        self.assertEqual(r["Ovb"]["interval"], [0., 0.])
        self.assertEqual(r["Ovb"]["changed"], 0)

    def test_legal_live(self):
        for line in ["ck", "cb200c", "b300b500c", "b19999c"]:
            self.assertTrue(grade.live(line))
        for line in ["f", "b200f", "b19999b20000c", "b20000f"]:
            self.assertFalse(grade.live(line))
        for line in ["", "k", "c", "cc", "cf", "ck/", "b199c", "b300b499c", "b20001c",
                     "b0200c", "b200k", "b20000b20000c", "b200c/", "ff"]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                grade.live(line)

    def test_reject_bad_schedule(self):
        for rows in (self.rows[:-1], self.rows+self.rows[:1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                grade.schedule(rows)
        for k, v in [("pair", True), ("pos", False), ("live", 1), ("live", True), ("pre", "ck"),
                     ("hero", [0, 0]), ("foe", [1, 5]), ("opponent", "extra"), ("win", 1)]:
            with self.subTest(k=k), patch.dict(self.rows[1], {k: v}), self.assertRaises(ValueError):
                grade.schedule(self.rows)
        with patch.dict(self.rows[0], hero=self.rows[0]["foe"]), self.assertRaises(ValueError):
            grade.schedule(self.rows)

    def test_reject_mismatched_models(self):
        def check():
            return grade.predictions(grade.schedule(self.rows), self.policies, self.forecasts)
        r = self.forecasts[0]
        wrong = CLS.copy()
        wrong[0], wrong[-1] = wrong[-1], wrong[0]
        bad = [("cls", wrong), ("training", r["training"][::-1]), ("training", ["Lynx", "River"]),
               ("base", r["pooled"]), ("pooled", [0]*169), ("pooled", [1.]*169),
               ("pooled", [1/168]*168), ("pooled", [float("nan")]*169), ("pos", True),
               ("pre", "b200c"), ("pair", 0)]
        for k, v in bad:
            with self.subTest(k=k), patch.dict(r, {k: v}), self.assertRaises(ValueError):
                check()
        for k, v in [("cls", wrong), ("base", r["pooled"])]:
            with patch.dict(self.policies[0], {k: v}), self.assertRaises(ValueError):
                check()
        for which in ("policies", "forecasts"):
            items = getattr(self, which)
            for invalid in (items[:-1], items+items[:1]):
                with patch.object(self, which, invalid), self.assertRaises(ValueError):
                    check()
        with self.assertRaises(ValueError):
            grade.unique([("pre", "ck"), ("pre", "f")])


if __name__ == "__main__":
    unittest.main()
