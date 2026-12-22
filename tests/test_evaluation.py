import os
import unittest

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

import deepbatch as db


class EvaluationTests(unittest.TestCase):
    def test_adaptive_location_calibrates_search(self):
        batch = pd.Series([0, 1] * 8)
        strata = pd.Series([0] * 8 + [1] * 8)
        y = pd.DataFrame(np.random.default_rng(42).normal(size=(16, 1)))
        p = db.adaptive_location_test(y, batch, strata=strata, permutations=99)
        # With one feature both statistics are identical, so selection costs nothing.
        self.assertEqual(p.dense_p, p.sparse_p)
        self.assertEqual(p.omnibus_p, p.dense_p)
        y["signal"] = batch
        p = db.adaptive_location_test(y, batch, strata=strata, permutations=99)
        self.assertGreaterEqual(p.omnibus_p, min(p.dense_p, p.sparse_p))
        self.assertLessEqual(p.omnibus_p, 0.05)
        with self.assertRaises(ValueError):
            db.adaptive_location_test(y, batch, strata=batch)

    def setUp(self):
        self.y = pd.DataFrame(np.random.default_rng(44).normal(size=(36, 16)))
        self.b = pd.Series(np.repeat(["X", "Y", "Z"], 12))

    def test_pc_denominator(self):
        expected = db.fit_batch(self.y, self.b).global_scores
        actual = db.pc_batch_share(self.y, self.b, retain=1)
        np.testing.assert_allclose(actual[expected.index], expected)
        clipped = db.pc_batch_share(self.y, self.b, clip_mad=3)
        self.assertGreaterEqual(clipped.retained_fraction, 0.9)

    def test_guided_pca_against_covariance_matrix(self):
        x = (self.y - self.y.mean()).to_numpy()
        sums = self.y.sub(self.y.mean()).groupby(self.b).sum().to_numpy()
        _, directions = np.linalg.eigh(sums.T @ sums)
        expected = np.var(x @ directions[:, -1]) / np.linalg.eigvalsh(x.T @ x / len(x))[-1]
        result = db.guided_pca(self.y, self.b, permutations=19, seed=7)
        self.assertAlmostEqual(result.delta, expected)
        self.assertGreaterEqual(result.p_value, 1 / 20)
        self.assertTrue(result.equals(db.guided_pca(self.y, self.b[::-1], permutations=19, seed=7)))

    def test_f_tests_and_silhouette(self):
        x = self.y.iloc[:24].copy()
        x["constant"] = 2
        out = db.feature_batch_tests(x, self.b.iloc[:24])
        other = ttest_ind(x.iloc[:12, :-1], x.iloc[12:, :-1])
        np.testing.assert_allclose(out.p_value.iloc[:-1], other.pvalue)
        self.assertTrue(np.all(out.bh_q.iloc[:-1] >= out.p_value.iloc[:-1]))
        self.assertTrue(np.isnan(out.bh_q.iloc[-1]))
        ss = db.silhouette(pd.DataFrame({"x": [0, 2, 8]}), pd.Series(["a", "a", "b"]), chunk_size=1)
        np.testing.assert_allclose(ss, [0.75, 2 / 3, 0])

    def test_reference_and_qc(self):
        refs = pd.DataFrame([[1., 1.], [3., 1.], [4., 4.], [6., 4.]])
        b = pd.Series(["A", "A", "B", "B"])
        estimates = db.reference_contrast(refs, b, refs, b, target="B", baseline="A")
        np.testing.assert_allclose(estimates.iloc[:, :4], 3)
        metrics = db.qc_metrics(refs, refs)
        np.testing.assert_allclose(metrics.d_ratio_pct, 100.)
        np.testing.assert_allclose(metrics.qc_rsd_pct, 100 * refs.std() / refs.mean())
        with self.assertRaises(ValueError):
            db.qc_metrics(refs, -refs)

    @unittest.skipUnless(os.getenv("DEEPBATCH_TEST_RSCRIPT"), "Optional R integration")
    def test_upstream(self):
        extra = {"rscript": os.environ["DEEPBATCH_TEST_RSCRIPT"], "permutations": 49}
        g = pd.DataFrame({"group": list("ab") * 18})
        x = np.exp(self.y + 5)
        out = db.r_evaluation(x, self.b, method="permanova", protected=g, **extra)
        expected = db.fit_batch(x, self.b, g).global_scores.batch_share_total
        self.assertAlmostEqual(out.loc["Batch", "R2"], expected)
        self.assertIn("Groups", db.r_evaluation(x, self.b, method="permdisp", **extra).index)
        shares = db.r_evaluation(x, self.b, method="variancePartition", protected=g, **extra)
        np.testing.assert_allclose(shares.sum(axis=1), 1)
        # Upstream VSN requires enough features to estimate its transformation.
        intensities = pd.DataFrame(np.exp(np.random.default_rng(44).normal(5, 0.5, (36, 80))))
        pv = db.r_evaluation(intensities, self.b, method="pvca", protected=g, **extra)
        self.assertAlmostEqual(pv.retained_share.sum(), 1)

    @unittest.skipUnless(os.getenv("DEEPBATCH_TEST_SCIB"), "Optional AnnData integration")
    def test_single_cell(self):
        from anndata import AnnData

        x = np.random.default_rng(22).normal(size=(600, 25))
        obs = pd.DataFrame({"batch": pd.Categorical(list("AB") * 300),
                            "label": pd.Categorical(list("XYZ") * 200)},
                           index=[f"s{i}" for i in range(600)])
        data = AnnData(x, obs=obs)
        data.obsm["before"] = x[:, :10].copy()
        data.obsm["after"] = x[:, 2:12].copy()
        table = db.single_cell_evaluation(data, batch_key="batch", label_key="label",
                                          embeddings=["after"], pre_integrated_embedding_obsm_key="before",
                                          progress_bar=False, n_jobs=1)
        self.assertIn("after", table.index)
        self.assertGreater(table.loc["after"].count(), 6)

