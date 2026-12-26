"""Score locked leave-one-opponent-out holding forecasts in nats per dealt leg."""
import argparse
import json
from math import fsum, log, sqrt
from pathlib import Path
import random
import re
import numpy as np

# Opponent -> (dealer seed, number of duplicate pairs)
SCHEDULE = {"River": (327119, 2048), "Lynx": (781513, 512), "Ovb": (493527, 128)}
SIMULTANEOUS = 2.393980
NOMINAL = 1.959964
ROW = {"opponent", "pair", "pos", "pre", "live", "hero", "foe"}
FORECAST = {"opponent", "pos", "pre", "training", "cls", "base", "pooled"}
MOVE = re.compile(r"b[1-9][0-9]{0,4}|[ckf]")

# Independent implementation of G4's cards.rs combos() and net.rs class_of().
HI, LO = np.tril_indices(52, -1)
CLASS = np.where(HI % 4 == LO % 4, HI // 4 * 13 + LO // 4, LO // 4 * 13 + HI // 4)
SIZE = np.bincount(CLASS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def read(path):
    with path.open() as f:
        for line in f:
            r = json.loads(line, object_pairs_hook=unique)
            require(isinstance(r, dict), "expected object")
            yield r


def live(pre):
    """Require a closed, legal 50/100 preflop line, with no later actions."""
    paid, increment, offset, p = [100, 50], 100, 0, 1
    while offset < len(pre):
        m = MOVE.match(pre, offset)
        require(m is not None, "preflop syntax")
        a = m.group()
        high = paid[1-p]
        facing = paid[p] < high
        if a[0] == "b":
            total = int(a[1:])
            require(high < 20000 and min(20000, high + increment) <= total <= 20000,
                    "illegal raise")
            paid[p], increment = total, total - high
        elif a == "f":
            require(facing and m.end() == len(pre), "illegal fold")
            return False
        else:
            require(a == ("c" if facing else "k"), "illegal call or check")
            if offset:
                require(m.end() == len(pre), "action after close")
                return high < 20000
            paid[p] = high
        p, offset = 1-p, m.end()
    raise ValueError("unclosed preflop")


def key(r):
    require(type(r.get("pos")) is int and r["pos"] in (0, 1)
            and isinstance(r.get("pre"), str), "bad seat or line")
    return r["pos"], r["pre"]


def schedule(rows):
    grouped = {name: [] for name in SCHEDULE}
    for r in rows:
        require(r.keys() == ROW and isinstance(r["opponent"], str)
                and r["opponent"] in grouped, "unexpected leg")
        name = r["opponent"]
        seed, n = SCHEDULE[name]
        pair, pos = divmod(len(grouped[name]), 2)
        require(pair < n and type(r["pair"]) is int and r["pair"] == pair
                and key(r)[0] == pos, "duplicate pair schedule")
        require(r["live"] is live(r["pre"]), "live status")
        if pos == 0:
            # The dealer uses suit-major ids. Rust and the projections are rank-major.
            deck = random.Random(f"river-rnad-v1/{seed}/{pair}/cards").sample(range(52), 9)
            hands = [sorted((v % 13) * 4 + v // 13 for v in deck[j:j+2]) for j in (0, 2)]
        else:
            previous = grouped[name][-1]
            hands = [previous["foe"], previous["hero"]]
        require([r["hero"], r["foe"]] == hands and
                all(type(v) is int for v in r["hero"] + r["foe"]), "private deal")
        grouped[name].append(r)
    for name, (_, n) in SCHEDULE.items():
        require(len(grouped[name]) == 2*n, f"incomplete {name}")
    return grouped


def classes(r):
    c = r.get("cls")
    require(isinstance(c, list) and len(c) == 1326 and all(type(x) is int for x in c)
            and np.array_equal(c, CLASS), "G4 class map")


def mass(v, tol=1e-10):
    require(isinstance(v, list) and len(v) == 169
            and all(type(x) in (int, float) and 0 < x <= 1 for x in v), "class masses")
    q = np.asarray(v, dtype=np.float64)
    require(abs(q.sum() - 1) <= tol, "class mass sum")
    return q / q.sum()


def predictions(groups, policies, forecasts):
    required = {(name, *key(r)) for name, rows in groups.items() for r in rows if r["live"]}
    prefixes = {k[1:] for k in required}
    original = {}
    for p in policies:
        k = key(p)
        require(k in prefixes and k not in original, "extra or duplicate G4 policy")
        classes(p)
        original[k] = mass(p.get("base"), 1e-4)
    require(original.keys() == prefixes, "incomplete G4 policies")

    result = {}
    for r in forecasts:
        require(r.keys() == FORECAST and isinstance(r["opponent"], str), "forecast schema")
        name = r["opponent"]
        k = name, *key(r)
        require(k in required and k not in result, "extra or duplicate forecast")
        require(r["training"] == sorted(set(SCHEDULE) - {name}), "incorrect training split")
        classes(r)
        base, pooled = mass(r["base"]), mass(r["pooled"])
        require(np.allclose(base, original[k[1:]], rtol=1e-12, atol=0), "G4 base mismatch")
        # Each class mass is shared by all its unblocked and blocked combos.
        q = (np.stack((base, pooled)) / SIZE)[:, CLASS]
        require(np.all(q > 0), "zero holding mass")
        result[k] = q
    require(result.keys() == required, "missing live forecast")
    return result


def logp(q, hero, foe):
    """Two log probabilities for the exact opposing holding before the flop."""
    a, b = hero
    i, j = foe
    require(0 <= a < b < 52 and 0 <= i < j < 52 and len(set(hero + foe)) == 4,
            "invalid holding")
    keep = (LO != a) & (LO != b) & (HI != a) & (HI != b)
    require(np.count_nonzero(keep) == 1225, "invalid blocker count")
    slot = j * (j-1) // 2 + i
    return tuple(log(float(v[slot])) - log(float(v[keep].sum())) for v in q)


def paired(x):
    """One observation per complete duplicate pair, with equal seat weights."""
    n = len(x)
    require(n >= 2, "too few pairs")
    mean = fsum(x) / n
    deviations = [v - mean for v in x]
    ss = fsum(d*d for d in deviations)
    se = sqrt(ss / (n*(n-1)))
    top = max(range(n), key=lambda i: abs(deviations[i]))
    return dict(pairs=n, mean=mean, se=se,
                interval=[mean - SIMULTANEOUS*se, mean + SIMULTANEOUS*se],
                nominal_interval=[mean - NOMINAL*se, mean + NOMINAL*se],
                nonzero_pairs=sum(v != 0 for v in x),
                influence=dict(pair=top if ss else None, value=x[top] if ss else None,
                               max_squared_share=deviations[top]**2/ss if ss else None,
                               max_abs_mean_shift=abs(deviations[top])/(n-1),
                               leave_one_out_range=[mean-max(deviations)/(n-1),
                                                    mean-min(deviations)/(n-1)]))


def means(legs):
    # For a terminal leg the recorded zero is a contribution to a per-deal
    # score. There is no post-action holding forecast to evaluate on that leg.
    live_count = sum(active for active, _, _ in legs)
    values = {"base": [a for _, a, _ in legs], "pooled": [b for _, _, b in legs],
              "pooled_minus_base": [b-a for _, a, b in legs]}
    return dict(legs=len(legs), live=live_count,
                changed=sum(a != b for _, a, b in legs),
                improved=sum(b > a for _, a, b in legs),
                unconditional={k: fsum(v)/len(legs) for k, v in values.items()},
                conditional={k: fsum(v)/live_count if live_count else None for k, v in values.items()})


def evaluate(name, rows, forecasts):
    legs = []
    keys = set()
    for r in rows:
        if r["live"]:
            k = name, *key(r)
            keys.add(k)
            legs.append((True, *logp(forecasts[k], r["hero"], r["foe"])))
        else:
            legs.append((False, 0., 0.))
    diff = [b-a for _, a, b in legs]
    estimates = paired([(a+b)*.5 for a, b in zip(diff[::2], diff[1::2])])
    center = len(legs)//2
    require(center % 2 == 0, "split pair")
    return dict(**estimates, **means(legs), live_prefixes=len(keys),
                changed_forecasts=sum(not np.array_equal(*forecasts[k]) for k in keys),
                by_seat=[means(legs[pos::2]) for pos in (0, 1)],
                by_half=[means(legs[:center]), means(legs[center:])])


def report(directory):
    groups = schedule(read(directory / "rows.jsonl"))
    forecasts = predictions(groups, read(directory / "policies.jsonl"),
                             read(directory / "forecast.jsonl"))
    results = {name: evaluate(name, rows, forecasts) for name, rows in groups.items()}
    results["common_gain"] = all(r["interval"][0] > 0 for r in results.values())
    results.update(unit="nats per dealt leg", simultaneous_z=SIMULTANEOUS, nominal_z=NOMINAL)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(report(parser.parse_args().directory), indent=2, sort_keys=True, allow_nan=False))
