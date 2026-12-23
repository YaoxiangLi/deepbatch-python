import importlib.util
import unittest

import numpy as np
import pandas as pd

import deepbatch as db

HAS_MPL = importlib.util.find_spec("matplotlib") is not None
if HAS_MPL:
    from deepbatch import plots


@unittest.skipUnless(HAS_MPL, "matplotlib not installed")
class Plots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = db.simulate({"batches": 3, "features": 60}, seed=2).observed
        cls.x, cls.obs = s.matrix, s.obs.copy()
        cls.obs["order"] = np.arange(len(cls.obs))
        cls.obs["reference"] = np.arange(len(cls.obs)) % 4 == 0
        cls.obs["donor"] = np.arange(len(cls.obs)) // 2
        cls.after = db.correct(cls.x, cls.obs, method="limma", protected="group").matrix

    def test_every_plot_draws_with_and_without_corrected_data(self):
        x, o = self.x, self.obs
        for after in (None, self.after):
            figures = [plots.plot_pca(x, o.batch, after, ellipse=True), plots.plot_scree(x, after),
                       plots.plot_embedding(x, o.batch, after, method="pcoa"),
                       plots.plot_embedding(2 ** x, o.batch, None if after is None else 2 ** after, method="bray"),
                       plots.plot_heatmap(x, o, "batch", "group", after), plots.plot_heatmap(x, o, "batch"),
                       plots.plot_dendrogram(x, o.batch, after), plots.plot_mean_variance(x, o.batch, after),
                       plots.plot_features(x, o, "batch", after=after, by="group"),
                       plots.plot_control_chart(x, o, after=after), plots.plot_drift(x, o, after=after),
                       plots.plot_replicates(x, o, "donor", after=after)]
            for f in figures:
                f.draw_without_rendering()
        for f in (plots.plot_ma(x, o.batch), plots.plot_forest(x, o, "batch", "group"),
                  plots.plot_qq(db.feature_batch_tests(x, o.batch)), plots.plot_rsd({"a": x, "b": self.after}, o),
                  plots.plot_tradeoff(db.compare_methods(x, o, protected="group", repeats=1))):
            f.draw_without_rendering()

    def test_many_batches_fall_back_to_grey(self):
        labels = pd.Series([f"b{i % 12}" for i in range(len(self.x))], index=self.x.index)
        for f in (plots.plot_embedding(self.x, labels, method="pcoa"), plots.plot_dendrogram(self.x, labels),
                  plots.plot_mean_variance(self.x, labels), plots.plot_pca(self.x, labels, ellipse=True)):
            f.draw_without_rendering()

    def test_numbers_behind_the_plots(self):
        rsd = plots._rsd(pd.DataFrame({"a": np.log2([1.0, 2.0, 3.0]), "b": [1.0, 1.0, 1.0]}), True)
        np.testing.assert_allclose(rsd, [50, 0], atol=1e-10)
        t = np.arange(10.0)
        np.testing.assert_allclose(plots._smooth(t, 3 + 2 * t, np.array([-5, 4.5, 20])), [3, 12, 21])
        self.assertIsNone(plots._smooth(t[:3], t[:3], t))
        # Principal coordinates of Euclidean distances are the principal components.
        dots = plots.plot_embedding(self.x, self.obs.batch, method="pcoa").axes[0].collections
        got = np.sort(np.concatenate([np.asarray(c.get_offsets())[:, 0] for c in dots]))
        np.testing.assert_allclose(got, np.sort(db.detection.pca_scores(self.x, 2)[0].PC1), atol=1e-8)

    def test_missing_map(self):
        x = self.x.copy()
        x.iloc[(self.obs.batch == self.obs.batch.iloc[0]).to_numpy().nonzero()[0], :5] = np.nan
        plots.plot_missing(x, self.obs, "batch").draw_without_rendering()
        with self.assertRaisesRegex(ValueError, "no missing"):
            plots.plot_missing(self.x, self.obs, "batch")

    def test_clear_errors(self):
        o = self.obs
        with self.assertRaisesRegex(ValueError, "reference"):
            plots.plot_control_chart(self.x, o.drop(columns="reference"))
        with self.assertRaisesRegex(ValueError, "run-order"):
            plots.plot_drift(self.x, o.drop(columns="order"))
        with self.assertRaisesRegex(ValueError, "no replicates"):
            plots.plot_replicates(self.x, o.assign(donor=range(len(o))), "donor")
        with self.assertRaisesRegex(ValueError, "Unknown feature"):
            plots.plot_features(self.x, o, "batch", "nope")
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            plots.plot_embedding(self.x - 100, o.batch, method="bray")

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn not installed")
    def test_tsne(self):
        plots.plot_embedding(self.x, self.obs.batch, method="tsne").draw_without_rendering()

    @unittest.skipUnless(importlib.util.find_spec("umap"), "umap-learn not installed")
    def test_umap(self):
        plots.plot_embedding(self.x, self.obs.batch).draw_without_rendering()


if __name__ == "__main__":
    unittest.main()
