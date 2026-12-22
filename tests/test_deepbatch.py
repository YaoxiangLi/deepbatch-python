import unittest

import numpy as np
import pandas as pd

import deepbatch as db


class DeepBatchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(22)
        self.group = pd.Series([0] * 20 + [1] * 20, name="group")
        self.batch = pd.Series([0] * 15 + [1] * 5 + [0] * 5 + [1] * 15)
        self.y = pd.DataFrame(rng.normal(size=(40, 3)))
        self.y[0] += self.batch * 2 + self.group
        self.y["constant"] = 2.0

    def test_nested_models(self):
        fit = db.fit_batch(self.y, self.batch[::-1], self.group.to_frame())
        x = np.column_stack((np.ones(40), self.group, self.batch))
        beta, *_ = np.linalg.lstsq(x, self.y, rcond=None)
        full = self.y.to_numpy() - x @ beta
        red = self.y.to_numpy() - x[:, :2] @ np.linalg.lstsq(x[:, :2], self.y, rcond=None)[0]
        extra = (red ** 2).sum() - (full ** 2).sum()
        self.assertAlmostEqual(fit.global_scores.batch_share_total,
                               extra / ((self.y - self.y.mean()) ** 2).sum().sum())
        self.assertAlmostEqual(fit.global_scores.batch_share_remaining, extra / (red ** 2).sum())
        self.assertTrue(np.isnan(fit.features.loc["constant", "partial_r2"]))
        pred = fit.contrast_distortion(self.group, case=1, control=0)
        np.testing.assert_allclose(pred.distortion, beta[2] * 0.5, atol=1e-12)
        corrected = fit.correct(self.y, self.batch)
        np.testing.assert_allclose(corrected.mean(), self.y.mean(), atol=1e-12)
        np.testing.assert_allclose(np.linalg.lstsq(x, corrected, rcond=None)[0][1], beta[1], atol=1e-12)

    def test_invalid_designs(self):
        with self.assertRaises(ValueError):
            db.fit_batch(self.y, self.group, self.group.to_frame())
        with self.assertRaises(ValueError):
            db.fit_batch(self.y, self.batch.iloc[1:])
        bad = self.y.copy()
        bad.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            db.fit_batch(bad, self.batch)

    def test_common_reference(self):
        ref = pd.DataFrame({"f": [1., 3., 4., 6.]})
        b = pd.Series(["a", "a", "b", "b"])
        result = db.reference_correct(ref, b, ref, b)
        np.testing.assert_allclose(result.groupby(b).mean()["f"], 3.5)
        np.testing.assert_allclose(db.reference_dispersion(ref, b).rms_distance, np.sqrt(2))

    def test_assays(self):
        c = pd.DataFrame([[0, 4], [2, 2]])
        np.testing.assert_allclose(db.log_cpm(c), np.log2(c / 4 * 1e6 + 0.5))
        odds = db.methylation_log_odds(c, c * 2)
        self.assertTrue(np.isnan(odds.iloc[0, 0]))
        self.assertEqual(odds.iloc[1, 0], 0)
        np.testing.assert_allclose(db.detection_rates(c > 0, pd.Series(["a", "a"])), [[0.5, 1]])
        cols = ["chrom", "start", "end"]
        left = pd.DataFrame([["chr1", 2, 7], ["chr1", 0, 5]], columns=cols)
        right = pd.DataFrame([["chr1", 5, 10]], columns=cols)
        self.assertAlmostEqual(db.peak_jaccard(left, right), 0.2)
        self.assertTrue(np.isnan(db.peak_jaccard(left.iloc[:0], right.iloc[:0])))


if __name__ == "__main__":
    unittest.main()

