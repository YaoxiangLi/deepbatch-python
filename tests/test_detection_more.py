import importlib.util
import unittest

import numpy as np
import pandas as pd

import deepbatch as db


def study(shift=0.8, seed=0, n=36, p=50):
    r = np.random.default_rng(seed)
    names = [f"s{i}" for i in range(n)]
    obs = pd.DataFrame({"batch": np.repeat(["a", "b", "c"], n // 3), "group": np.tile(["x", "y"], n // 2)}, names)
    x = r.normal(10, 1, (n, p)) + shift * r.normal(0, 1, (3, p))[np.repeat([0, 1, 2], n // 3)]
    return pd.DataFrame(x, names, [f"f{i}" for i in range(p)]).round(6), obs


def gaps(x, obs, extra=2.0, seed=1):
    """Values go missing more often in batch 'a' for the first ten features, and in group 'y' for all."""
    r = np.random.default_rng(seed)
    lift = extra * np.outer(obs.batch == "a", np.arange(x.shape[1]) < 10) + np.outer(obs.group == "y", np.ones(x.shape[1]))
    return x.mask(r.random(x.shape) < 1 / (1 + np.exp(2 - lift)))


class DetectionMoreTests(unittest.TestCase):
    def test_anosim_and_mmd_see_a_shift_and_not_its_absence(self):
        for shift, low, high in ((0.8, 0, 0.011), (0.0, 0.05, 1)):
            x, obs = study(shift)
            for test in (db.anosim_test, db.mmd_test):
                self.assertTrue(low <= test(x, obs.batch, permutations=99)["p_value"] <= high)
        apart = pd.DataFrame(np.r_[np.arange(5), 100 + np.arange(5)].reshape(-1, 1) + 0.0)
        self.assertAlmostEqual(db.anosim_test(apart, pd.Series(list("aaaaabbbbb")), permutations=9)["anosim_r"], 1)

    def test_pvca_shares(self):
        x, obs = study()
        s = db.pvca(x, obs, protected="group")
        self.assertEqual(list(s.index), ["batch", "group", "batch:group", "residual"])
        self.assertAlmostEqual(s.sum(), 1)
        self.assertGreater(s.batch, 0.25)
        self.assertLess(db.pvca(*study(0), protected="group").batch, 0.1)
        self.assertEqual(list(db.pvca(x, obs, protected="group", interactions=False).index), ["batch", "group", "residual"])
        with self.assertRaisesRegex(ValueError, "Group numeric"):
            db.pvca(x, obs.assign(age=np.arange(36.0)), protected="age")

    def test_missing_values(self):
        x, obs = study()
        got = db.missing_by_batch(gaps(x, obs, 4), obs, protected="group", permutations=99)
        self.assertLess(got.overall.p_value, 0.02)
        self.assertGreater((got.features.bh_q[:10] < 0.05).sum(), 3)
        self.assertLess((got.features.bh_q[10:] < 0.05).sum(), 3)
        self.assertGreater(db.missing_by_batch(gaps(x, obs, 0), obs, protected="group", permutations=99).overall.p_value, 0.05)
        with self.assertRaisesRegex(ValueError, "no missing values"):
            db.missing_by_batch(x, obs)
        with self.assertRaisesRegex(ValueError, "fully confounded"):
            db.missing_by_batch(gaps(x, obs), obs.assign(group=obs.batch), protected="group")

    def test_unusual_samples(self):
        x, obs = study()
        self.assertFalse(db.outlier_samples(x, obs, protected="group").unusual.any())
        x.iloc[3] += 3
        x.iloc[20] = 10 + 4 * (x.iloc[20] - 10)
        x.iloc[30, :2] = 60
        got = db.outlier_samples(x.mask(np.random.default_rng(0).random(x.shape) < 0.05), obs, protected="group")
        self.assertEqual(list(np.flatnonzero(got.unusual)), [3, 20, 30])
        self.assertIn("level", got.reason.iloc[3])
        self.assertIn("spread", got.reason.iloc[20])
        self.assertEqual(got.reason.iloc[30], "distance")
        with self.assertRaisesRegex(ValueError, "at least five"):
            db.outlier_samples(x[8:], obs[8:])

    @unittest.skipUnless(importlib.util.find_spec("inmoose"), "inmoose not installed")
    def test_counts(self):
        r = np.random.default_rng(0)
        obs = pd.DataFrame({"batch": list("aabb") * 3, "group": list("xy") * 6})
        mean = 60 * np.exp(np.outer(obs.batch == "b", np.arange(80) < 15) * 1.5)
        y = pd.DataFrame(r.negative_binomial(10, 10 / (10 + mean))).assign(empty=0)
        got = db.count_batch_tests(y, obs, protected="group")
        self.assertGreater((got.bh_q[:15] < 0.05).mean(), 0.9)
        self.assertLess((got.bh_q[15:80] < 0.05).mean(), 0.1)
        self.assertTrue(np.isnan(got.F["empty"]))
        with self.assertRaisesRegex(ValueError, "integer counts"):
            db.count_batch_tests(y + 0.5, obs)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib not installed")
    def test_report_mentions_gaps_and_unusual_samples(self):
        import tempfile
        from pathlib import Path
        x, obs = study()
        x.iloc[3] += 5
        with tempfile.TemporaryDirectory() as d:
            db.report(x, obs, Path(d) / "r.html", protected="group", raw=gaps(x, obs, 4), permutations=99)
            text = (Path(d) / "r.html").read_text()
        self.assertIn("Unusual within their batch: s3 (level", text)
        self.assertIn("Values are missing more often in some batches", text)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib not installed")
    def test_plot(self):
        x, obs = study()
        fig = db.plots.plot_pvca(x, obs, "batch", "group", db.correct(x, obs, protected="group").matrix)
        self.assertEqual([t.get_text() for t in fig.axes[0].get_yticklabels()], ["batch", "group", "batch:group", "residual"])
        self.assertLess(fig.axes[1].patches[0].get_width(), 0.05)


if __name__ == "__main__":
    unittest.main()
