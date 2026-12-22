import unittest
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import t

from deepbatch import fit_batch


class BatchMagnitudeTests(unittest.TestCase):
    def setUp(self):
        self.y = pd.DataFrame({"x": [2, 1, 0, 4, 6, 2, 1, 3, 6],
                               "y": [4, 3, 2, 1, 0, 2, 4, 1, 2]})
        self.group = pd.DataFrame({"g": [0, 0, 1, 0, 1, 1, 0, 1, 1]})
        self.b = pd.Series(list("AAABBBCCC"))
        self.fit = fit_batch(self.y, self.b, self.group)

    def test_distance_fixture(self):
        # Independently computed in base R using squared Euclidean distances:
        # G = -H D^2 H / 2, H = I - 11'/n; trace((P_full - P_group)G)
        # = 15.511111111111113 and trace(G) = 52.44444444444444.
        self.assertAlmostEqual(self.fit.global_scores.batch_share_total, 0.2957627118644068)
        self.assertAlmostEqual(self.fit.batch_contrast("C", "B").loc["x", "standard_error"],
                               1.704025734460517)  # base R lm, B as reference

    def test_each_pair_against_single_feature_regression(self):
        for batch, reference in permutations("ABC", 2):
            third = (set("ABC") - {batch, reference}).pop()
            design = np.column_stack([np.ones(9), self.group, self.b == batch, self.b == third])
            result = self.fit.batch_contrast(batch, reference, confidence=0.9)
            for feature, y in self.y.items():
                beta = np.linalg.lstsq(design, y, rcond=None)[0]
                residual = y - design @ beta
                variance = np.dot(residual, residual) / 5
                se = np.sqrt(variance * np.linalg.inv(design.T @ design)[2, 2])
                margin = t.ppf(0.95, 5) * se
                np.testing.assert_allclose(result.loc[feature],
                                           [beta[2], se, beta[2] - margin, beta[2] + margin])

    def test_order_and_relabel(self):
        labels = self.b.map({"A": 9, "B": 4, "C": 2})
        fit = fit_batch(self.y.iloc[::-1], labels, self.group)
        np.testing.assert_allclose(fit.global_scores, self.fit.global_scores)
        np.testing.assert_allclose(fit.features, self.fit.features)
        np.testing.assert_allclose(fit.batch_contrast(4, 9), self.fit.batch_contrast("B", "A"))

    def test_adjusted_share(self):
        reduced = np.column_stack([np.ones(9), self.group])
        full = np.column_stack([reduced, self.b == "B", self.b == "C"])
        def residual_ss(x):
            return np.sum((self.y.to_numpy() - x @ np.linalg.lstsq(x, self.y, rcond=None)[0]) ** 2)
        expected = 1 - (residual_ss(full) / 5) / (residual_ss(reduced) / 7)
        self.assertAlmostEqual(self.fit.global_scores.adjusted_batch_share_remaining, expected)
        orthogonal = pd.DataFrame({"x": [-1, 0, 1] * 3})
        self.assertLess(fit_batch(orthogonal, self.b).global_scores.adjusted_batch_share_remaining, 0)
        constant = fit_batch(orthogonal * 0 + 1, self.b)
        self.assertTrue(constant.global_scores.isna().all())
        self.assertTrue(constant.features.isna().all().all())
        np.testing.assert_array_equal(constant.batch_contrast("A", "C"), 0)

    def test_invalid_contrasts(self):
        for args in [("A", "missing"), ("A", "A"), ("A", "B", 1)]:
            with self.assertRaises(ValueError):
                self.fit.batch_contrast(*args)

