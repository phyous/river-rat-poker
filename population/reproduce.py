"""Refit the three held-out models and check the published Population weights."""
import gzip
import json
from math import fsum
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

import grade
import model

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
WEIGHTS = HERE.parent / "engine" / "population" / "weights.json"


def average(fits):
    """Average coefficients before applying clipping and mixing with G4."""
    vectors = [fits[name]["theta"] for name in sorted(model.NAMES)]
    return [fsum(column) / len(vectors) for column in zip(*vectors, strict=True)]


def categories(mass):
    """Summarize a public distribution before removing any known cards."""
    row, col = np.divmod(np.arange(169), 13)
    return [mass[mask].sum() for mask in (row == col, row > col, np.maximum(row, col) == 12)]


def examples(policies, theta):
    print("\nPossible button hands, with River Rat in the big blind")
    print(f"{'Actions':12} {'Model':12} {'Pair':>10} {'Suited':>10} {'Any ace':>10}")
    for line in ("ck", "b250c", "b250b1000c"):
        view = model.public(policies[0, line])
        base, _ = model.design(view)
        for name, mass in (("G4", base), ("Population", model.forecast(view, theta))):
            pair, suited, ace = categories(mass)
            print(f"{line:12} {name:12} {pair:10.4%} {suited:10.4%} {ace:10.4%}")


def reproduce(directory):
    for filename in ("rows.jsonl", "policies.jsonl"):
        with gzip.open(DATA / (filename + ".gz")) as src, (directory / filename).open("xb") as dst:
            shutil.copyfileobj(src, dst)

    model.run(directory, directory)
    results = grade.report(directory)
    fits = json.loads((directory / "models.json").read_text())
    original = json.loads((DATA / "models.json").read_text())
    scores = json.loads((DATA / "report.json").read_text())

    print("Forecast gain over G4 in nats per hand, with simultaneous 95% intervals")
    for name in grade.SCHEDULE:
        np.testing.assert_allclose(fits[name]["theta"], original[name]["theta"], atol=1e-6, rtol=0)
        result = results[name]
        for key in ("pairs", "live", "mean", "se", "interval"):
            np.testing.assert_allclose(result[key], scores[name][key], atol=1e-7, rtol=0)
        low, high = result["interval"]
        print(f"{name:6} {result['mean']:+.5f} [{low:+.5f}, {high:+.5f}]")

    weights = json.loads(WEIGHTS.read_text())
    model.require(len(weights) == model.DIM, "unexpected published weight count")
    np.testing.assert_allclose(average(original), weights, atol=1e-14, rtol=0)
    np.testing.assert_allclose(average(fits), weights, atol=1e-6, rtol=0)
    print(f"All {model.DIM} refitted coefficients match the browser model within 1e-6.")
    policies = {model.key(row): row for row in grade.read(directory / "policies.jsonl")}
    examples(policies, weights)


if __name__ == "__main__":
    with TemporaryDirectory() as temporary:
        reproduce(Path(temporary))
