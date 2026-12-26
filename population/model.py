"""Frozen Population-01 fits and inference. All cards use rank-major IDs."""
import argparse
import json
from pathlib import Path
import re

import numpy as np


NAMES = frozenset(("River", "Lynx", "Ovb"))
RIDGE = .01
COMBOS = [(a, b) for b in range(52) for a in range(b)]
CLASS = [13*(b//4) + a//4 if a%4 == b%4 else 13*(a//4) + b//4 for a,b in COMBOS]
SIZE = np.bincount(CLASS)
PRIOR = SIZE / 1326
MASK = np.array([(1 << a) | (1 << b) for a,b in COMBOS])
# Relabeling the four suits bijects the legal foe holdings for any two
# hero hands in the same class. One representative per class suffices.
COMPAT = np.array([np.bincount(CLASS, weights=(MASK & MASK[CLASS.index(k)]) == 0)
                   for k in range(169)]) / SIZE
DIM = 72


def require(ok, message):
    if not ok:
        raise ValueError(message)


def public(policy):
    return {k: policy[k] for k in ("pos", "pre", "cls", "base")}


def design(view):
    """Return base probabilities and class by feature matrix for one public line."""
    require(set(view) == {"pos","pre","cls","base"}, "nonpublic field")
    seat, pre = view["pos"], view["pre"]
    require(view["cls"] == CLASS and type(seat) is int and seat in (0,1), "class map or seat")
    base = np.asarray(view["base"], dtype=float)
    require(base.shape == (169,) and np.all(base > 0) and abs(base.sum()-1) < 1e-4,
            "invalid G4 masses")
    base = base / base.sum()
    tokens = re.findall(r"b[1-9][0-9]*|[ck]", pre)
    require("".join(tokens) == pre and len(tokens) >= 2 and tokens[-1] in ("k","c"),
            "not a live preflop sequence")
    bets = [int(t[1:]) for t in tokens if t.startswith("b")]
    # On a closed raised line, the penultimate actor was the last raiser.
    raised_by_foe = bool(bets) and (len(tokens)-2) % 2 == seat
    context = np.array([1., seat-.5, float(raised_by_foe), float(not bets),
                        float(len(bets) >= 2),
                        np.clip(np.log2(bets[-1]/250)/3., -1, 1) if bets else 0.])
    i,j = np.divmod(np.arange(169), 13)
    hi,lo = np.maximum(i,j), np.minimum(i,j)
    pair, suited = (i == j).astype(float), (i > j).astype(float)
    # Broad rank strength and smooth gap, without a lookup trained on a rival.
    high, low = hi/6.-1., lo/6.-1.
    gap = np.maximum(hi-lo-1, 0)
    strength = .65*high + .35*low + .55*pair + .12*suited
    density = np.clip(np.log(base/PRIOR), -2., 3.)
    features = np.stack((high, low, pair, suited, hi == 12, (gap == 0) & (i != j),
                         strength, strength**2, density, density < -1.,
                         np.maximum(density, 0.), strength*density), axis=1)
    return base, (features[:,:,None] * context).reshape(169, DIM)


def forecast(view, theta):
    base, x = design(view)
    theta = np.asarray(theta, dtype=float)
    require(theta.shape == (DIM,) and np.isfinite(theta).all(), "bad coefficients")
    shift = x @ theta
    tilted = base * np.exp(np.clip(shift - base @ shift, -3., 3.))
    return .9 * tilted / tilted.sum() + .1 * base


def holding(cards):
    a, b = cards
    require(0 <= a < b < 52, "not a sorted holding")
    return CLASS[b*(b-1)//2 + a]


def key(row):
    return row["pos"], row["pre"]


class Loss:
    """Penalized negative conditional likelihood with exact card removal."""
    def __init__(self, sources, policies):
        require(len(sources) == 2, "expected two independent sources")
        obs, weights = [], []
        self.sizes = {}
        for name, rows in sorted(sources.items()):
            live = [r for r in rows if r["live"]]
            require(live and all(r["opponent"] == name for r in rows), "mixed family")
            self.sizes[name] = len(live)
            obs.extend(live)
            weights.extend([.5 / len(live)] * len(live))
        # Index only keys found in training. Held-out lines cannot change matrix shape.
        keys = sorted(set(map(key, obs)))
        index = {k:i for i,k in enumerate(keys)}
        base, self.x = map(np.stack, zip(*(design(public(policies[k])) for k in keys)))
        self.offset = np.log(base)
        self.w = np.asarray(weights)
        self.lines = np.array([index[key(r)] for r in obs])
        self.targets = np.array([holding(r["foe"]) for r in obs])
        self.compat = COMPAT[[holding(r["hero"]) for r in obs]]
        self.y = np.zeros_like(base)
        np.add.at(self.y, (self.lines, self.targets), self.w)
        self.constant = self.w @ np.log(SIZE[self.targets])

    def evaluate(self, theta, second=True):
        # Centering per line cancels analytically in the conditional likelihood.
        logits = self.offset + self.x @ theta
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)[self.lines] * self.compat
        z = p.sum(axis=1)
        loss = self.w @ np.log(z) - np.sum(self.y*logits) + self.constant
        loss += RIDGE * .5 * (theta @ theta)
        if not second:
            return loss
        p /= z[:,None]
        expected = np.zeros_like(self.y)
        np.add.at(expected, self.lines, self.w[:,None]*p)
        flat = self.x.reshape(-1, DIM)
        grad = flat.T @ (expected-self.y).ravel() + RIDGE * theta
        # Total class second moment minus within-observation outer products.
        hess = flat.T @ (flat * expected.reshape(-1,1))
        for k, x in enumerate(self.x):
            ix = self.lines == k
            mu = p[ix] @ x
            hess -= mu.T @ (mu * self.w[ix,None])
        hess += RIDGE * np.eye(DIM)
        return loss, grad, hess

    def solve(self):
        theta = np.zeros(DIM)
        for step in range(50):
            value, grad, hess = self.evaluate(theta)
            if np.linalg.norm(grad, ord=np.inf) < 1e-8:
                return dict(training=sorted(self.sizes), live=self.sizes, steps=step,
                            theta=theta.tolist())
            delta = np.linalg.solve(hess, grad)
            for n in range(32):
                d = delta * (2.**-n)
                if self.evaluate(theta-d, False) <= value - 1e-4*(grad @ d):
                    theta -= d
                    break
            else:
                raise ArithmeticError("line search failed")
        raise ArithmeticError("Newton did not converge")


def train(held_out, groups, policies):
    require(held_out in NAMES and groups.keys() == NAMES, "unknown fold")
    sources = {name: groups[name] for name in NAMES - {held_out}}
    return Loss(sources, policies).solve()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False)


def run(directory, dest):
    groups = {name: [] for name in NAMES}
    with (directory / "rows.jsonl").open() as f:
        for r in map(json.loads, f):
            groups[r["opponent"]].append(r)
    with (directory / "policies.jsonl").open() as f:
        policies = {key(p): p for p in map(json.loads, f)}
    models = {name: train(name, groups, policies) for name in sorted(NAMES)}
    with (dest / "models.json").open("x") as f:
        print(encode(models), file=f)
    with (dest / "forecast.jsonl").open("x") as f:
        for name, model in models.items():
            for k in sorted({key(r) for r in groups[name] if r["live"]}):
                view = public(policies[k])
                base, _ = design(view)
                result = dict(view, opponent=name, training=model["training"],
                              base=base.tolist(), pooled=forecast(view, model["theta"]).tolist())
                print(encode(result), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(args.directory, args.out or args.directory)
