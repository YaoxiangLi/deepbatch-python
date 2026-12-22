from pathlib import Path
import unittest

import numpy as np
import pandas as pd

import deepbatch as db
from deepbatch._cytometry import _som, _within_batches

DATA = Path(__file__).parent / "data"


def cells(seed=0, n=3000):
    """Cells of four types in three uneven batches, whose shifts differ between cell types. Returns seen, true, obs."""
    r = np.random.default_rng(seed)
    obs = pd.DataFrame({"batch": r.choice(list("ABC"), n, p=[0.55, 0.3, 0.15]), "type": r.integers(4, size=n)},
                       index=[f"c{i}" for i in range(n)])
    obs["group"] = np.where(r.random(n) < obs.batch.map({"A": 0.4, "B": 0.6, "C": 0.5}), "g1", "g2")
    clean = r.uniform(0.5, 6, (4, 10))[obs["type"]] + r.normal(0, 0.4, (n, 10))
    clean[:, 0] += 0.8 * (obs.group == "g2")
    clean = pd.DataFrame(clean, index=obs.index, columns=[f"m{i}" for i in range(10)])
    return clean + r.normal(0, 0.6, (3, 4, 10))[pd.factorize(obs.batch, sort=True)[0], obs["type"]], clean, obs


def error(y, clean, obs):
    """Error to the truth inside cell types, without the shift common to a type, which no method can know."""
    off = y - clean
    return np.sqrt(((off - off.groupby(obs["type"]).transform("mean")) ** 2).to_numpy().mean())


class CycombineTests(unittest.TestCase):
    def test_same_clusters_give_the_values_of_the_original(self):
        # Invented cells; each cluster holds a special case. The last columns are the output of cyCombine 0.3.0.
        d = pd.read_csv(DATA / "cycombine.csv", index_col=0)
        x, want = d.filter(regex="^m"), d.filter(regex="^original_").to_numpy()
        res = db.correct(x, d[["batch", "group", "cluster"]], method="cycombine", protected="group", clusters="cluster")
        got, alone = res.matrix.to_numpy(), d.cluster.isin(["one_batch", "one_each"])
        # The original loses the cells of a cluster in which every batch has a single cell; here they stay unchanged.
        self.assertTrue(np.array_equal(np.isnan(want).all(1), d.cluster == "one_each"))
        np.testing.assert_allclose(got[d.cluster != "one_each"], want[d.cluster != "one_each"], atol=1e-10)
        np.testing.assert_array_equal(got[alone], x[alone])
        self.assertGreater(np.abs(got - x)[~alone].to_numpy().max(), 1)
        notes = " ".join(res.warnings)
        self.assertIn("inside 6 clusters", notes)
        self.assertIn("too few cells: 12 of 222 cells", notes)
        self.assertIn("in one batch only: 69 of 222 cells", notes)
        self.assertIn("single cell of some batch: 32 of 222 cells", notes)

    def test_shifts_that_differ_between_cell_types_are_removed(self):
        x, clean, obs = cells()
        before = error(x, clean, obs)
        for scaling in ("zscore", "rank"):
            res = db.correct(x, obs, method="cycombine", protected="group", grid=(2, 2), scaling=scaling)
            self.assertLess(error(res.matrix, clean, obs), 0.1 * before)
        plain = db.correct(x, obs, method="combat", protected="group").matrix
        self.assertGreater(error(plain, clean, obs), 0.5 * before)
        # The protected difference stays, and no value leaves the range of its marker.
        means = res.matrix.m0.groupby([obs["type"], obs.group]).mean().unstack()
        np.testing.assert_allclose(means.g2 - means.g1, 0.8, atol=0.12)
        self.assertTrue(((res.matrix >= x.min()) & (res.matrix <= x.max())).all(axis=None))

    def test_seed_and_own_labels(self):
        x, clean, obs = cells(n=1000)
        first, again, seeded, repeated = (db.correct(x, obs, method="cycombine", grid=(6, 6), seed=s).matrix
                                          for s in (None, None, 1, 1))
        pd.testing.assert_frame_equal(first, again)
        pd.testing.assert_frame_equal(seeded, repeated)
        self.assertGreater(np.abs(first - seeded).to_numpy().max(), 1e-3)
        named = db.correct(x, obs, method="cycombine", clusters="type").matrix
        self.assertLess(error(named, clean, obs), 0.25 * error(x, clean, obs))
        # Labels with an index are matched to the cells by name.
        pd.testing.assert_frame_equal(db.correct(x, obs, method="cycombine", clusters=obs["type"][::-1]).matrix, named)
        pd.testing.assert_frame_equal(db.correct(x, obs, method="cycombine", clusters=list(obs["type"])).matrix, named)

    def test_markers_are_scaled_inside_batches(self):
        x, _, obs = cells(n=300)
        codes = pd.factorize(obs.batch)[0]
        x.loc[codes == 1, "m9"] = 4.0  # A marker without spread carries no information in that batch.
        z, rank = (_within_batches(x.to_numpy(), codes, scaling) for scaling in ("zscore", "rank"))
        for b in range(3):
            i, n = codes == b, (codes == b).sum()
            spread = np.r_[np.ones(9), b != 1]
            np.testing.assert_allclose(z[i].mean(0), 0, atol=1e-12)
            np.testing.assert_allclose(z[i].std(0, ddof=1), spread, atol=1e-12)
            np.testing.assert_allclose(np.sort(rank[i], axis=0), np.arange(1, n + 1)[:, None] / n * spread)
            np.testing.assert_array_equal(np.argsort(rank[i][:, 0]), np.argsort(x.to_numpy()[i, 0]))

    def test_map_separates_cell_types(self):
        _, clean, obs = cells()
        for grid in ((2, 2), (3, 3), (5, 4)):
            node = _som(clean.to_numpy(), grid)
            self.assertGreater(pd.crosstab(node, obs["type"]).max(axis=1).sum() / len(obs), 0.99)
            self.assertGreater(len(np.unique(node)), 0.6 * grid[0] * grid[1])
            # Differences of rounding size, or in the direction of the main axes, do not change the clusters.
            for other in (_som(clean.to_numpy() * (1 + 1e-13), grid), _som(-clean.to_numpy(), grid)):
                self.assertEqual((pd.crosstab(node, other) > 0).to_numpy().sum(), len(np.unique(node)))

    def test_unsuitable_input_is_refused(self):
        x, _, obs = cells(n=600)
        for message, change, options in (
                ("confounded", dict(group=obs.batch), {}),
                ("at least 640 cells", {}, {}),
                ("zscore", {}, dict(scaling="z", grid=(2, 2))),
                ("two whole numbers", {}, dict(grid=8)),
                ("no column 'lineage'", {}, dict(clusters="lineage")),
                ("one label for every cell", {}, dict(clusters=[1, 2, 3])),
                ("could not correct any cluster", {}, dict(clusters="batch"))):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                db.correct(x, obs.assign(**change), method="cycombine", protected="group", **options)
        with self.assertRaisesRegex(ValueError, "two markers"):
            db.correct(x[["m0"]], obs, method="cycombine")
        # Spread between markers cannot be estimated from one marker given twice.
        with self.assertRaisesRegex(ValueError, "could not correct any cluster"):
            db.correct(x[["m0"]].assign(copy=x.m0), obs, method="cycombine", grid=(2, 2))

    def test_raw_values_and_flat_markers_are_named(self):
        x, _, obs = cells(n=600)
        x = np.sinh(x) * 5
        x.loc[obs.batch == "B", "m3"] = 0
        res = db.correct(x, obs, method="cycombine", grid=(2, 2))
        self.assertIn("single value in a whole batch and were not aligned with it: m3.", " ".join(res.warnings))
        self.assertIn("Transform raw intensities first", " ".join(res.warnings))


class PresetTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(1)
        self.obs = pd.DataFrame({"batch": list("AB") * 25}, index=[f"c{i}" for i in range(50)])
        self.raw = pd.DataFrame(r.gamma(0.5, 80, (50, 6)) - 3, index=self.obs.index).rename(columns=str)
        self.raw.iloc[0] = 0  # An empty cell is kept as well.

    def test_inverse_hyperbolic_sine_of_every_cell(self):
        for options, cofactor in ({}, 5), ({"cofactor": 150}, 150):
            out = db.prepare(self.raw, self.obs, "cytometry", **options)
            np.testing.assert_allclose(cofactor * np.sinh(out.matrix), self.raw, atol=1e-9)
            self.assertEqual(out.steps, [f"Inverse hyperbolic sine with cofactor {cofactor}.",
                                         "Not constant: kept 6 of 6 features."])

    def test_wrong_scale_or_cofactor(self):
        with self.assertRaisesRegex(ValueError, "transformed already"):
            db.prepare(np.arcsinh(self.raw / 5), self.obs, "cytometry")
        with self.assertRaisesRegex(ValueError, "positive"):
            db.prepare(self.raw, self.obs, "cytometry", cofactor=0)
        flow = self.raw * 1000
        self.assertIn("150", " ".join(db.prepare(flow, self.obs, "cytometry").steps))
        self.assertNotIn("Warning", " ".join(db.prepare(flow, self.obs, "cytometry", cofactor=150).steps))


if __name__ == "__main__":
    unittest.main()
