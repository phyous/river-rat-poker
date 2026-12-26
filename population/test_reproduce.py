import unittest
from itertools import combinations

import numpy as np

import model
from reproduce import average, categories


class Reproduction(unittest.TestCase):
    def test_population_averages_coefficients(self):
        fits = {name: {"theta": [i, 2 * i]} for name, i in zip(sorted(model.NAMES), (1, 3, 8))}
        self.assertEqual(average(fits), [4, 8])
        fits["Lynx"]["theta"].pop()
        with self.assertRaises(ValueError):
            average(fits)

    def test_categories_against_individual_cards(self):
        # Use a nonuniform forecast so swapping the suited and unsuited axes fails.
        mass = np.arange(1., 170.)
        mass /= mass.sum()
        result = np.zeros(3)
        for a, b in combinations(range(52), 2):
            i, j = a // 4, b // 4
            pair, suited, ace = i == j, a % 4 == b % 4, j == 12
            count = 6 if pair else 4 if suited else 12
            weight = mass[model.holding((a, b))] / count
            result += np.array([pair, suited, ace]) * weight
        np.testing.assert_allclose(categories(mass), result, atol=1e-14, rtol=0)
