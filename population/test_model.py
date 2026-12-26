import math
import unittest

import numpy as np

import model as m


def example(pre="b250c"):
    q = m.PRIOR * np.linspace(.3, 1.6, 169)
    return dict(pos=0, pre=pre, cls=m.CLASS, base=(q/q.sum()).tolist())


def data():
    policies = {(0,k):example(k) for k in ("b250c","ck")}
    groups = {name:[dict(foe=[2,3], hero=[4,5], pos=0, pre="ck", opponent=name, live=True),
                    dict(foe=[0,8], hero=[2,3], pos=0, pre="b250c", opponent=name, live=True)]
              for name in m.NAMES}
    return groups, policies


class Model(unittest.TestCase):
    def test_exact_support(self):
        for idx, mask in enumerate(m.MASK):
            allowed = (m.MASK & mask) == 0
            self.assertEqual(allowed.sum(), 1225)
            counts = np.bincount(m.CLASS, weights=allowed)
            np.testing.assert_allclose(counts, m.COMPAT[m.CLASS[idx]] * m.SIZE)

    def test_conditional_loss(self):
        groups, pol = data()
        del groups["River"]
        objective = m.Loss(groups, pol)
        theta = np.zeros(m.DIM)
        actual = objective.evaluate(theta, False)
        def score(row):
            a,b = row["foe"]
            blocked = row["hero"]
            q = np.array(pol[m.key(row)]["base"])/m.SIZE
            combos = [q[c] for c,(i,j) in zip(m.CLASS,m.COMBOS)
                      if i not in blocked and j not in blocked]
            return math.log(sum(combos)) - math.log(q[m.holding([a,b])])
        self.assertAlmostEqual(actual, sum(map(score, groups["Ovb"]))/2)
        groups["Ovb"] *= 7
        self.assertAlmostEqual(actual, m.Loss(groups,pol).evaluate(theta,False))

    def test_grad_hessian(self):
        groups, pol = data()
        del groups["Lynx"]
        f = m.Loss(groups,pol).evaluate
        rng = np.random.default_rng(9)
        x = rng.normal(size=m.DIM)*.28
        _, g, h = f(x)
        self.assertGreater(np.linalg.eigvalsh(h).min(), m.RIDGE-1e-10)
        for v in rng.normal(size=(8,m.DIM)):
            eps = 1e-6
            a, ga, _ = f(x+eps*v)
            b, gb, _ = f(x-eps*v)
            self.assertAlmostEqual((a-b)/(2*eps), g @ v, places=7)
            np.testing.assert_allclose((ga-gb)/(2*eps), h @ v, atol=1e-8)

    def test_train_only_two(self):
        groups, pol = data()
        a = m.train("River", groups, pol)
        groups["River"] = None
        pol[(1,"b800c")] = object()
        b = m.train("River", groups, pol)
        self.assertEqual(a, b)
        self.assertEqual(a["training"], ["Lynx","Ovb"])
        del groups["River"]
        loss = m.Loss(groups,pol)
        f,g,_ = loss.evaluate(np.array(a["theta"]))
        self.assertLess(f, loss.evaluate(np.zeros(m.DIM),False))
        self.assertLess(np.max(np.abs(g)), 1e-8)

    def test_features(self):
        v = example()
        for k in ("hero","foe","opponent","board","pair","win","cls_extra"):
            with self.assertRaises(ValueError):
                m.forecast(v | {k:12}, np.zeros(m.DIM))
        q = m.forecast(v,np.zeros(m.DIM))
        np.testing.assert_allclose(q, v["base"])
        conservative = m.forecast(v,np.full(m.DIM,30.))
        self.assertTrue(np.all(conservative > .1*q))
        self.assertAlmostEqual(conservative.sum(),1.)
        self.assertFalse(np.array_equal(m.design(v)[1],m.design(v|dict(pos=1))[1]))

    def test_malformed_model(self):
        for theta in ([], [0]*71, [float("nan")]*72):
            with self.assertRaises(ValueError):
                m.forecast(example(),theta)


if __name__ == "__main__":
    unittest.main()
