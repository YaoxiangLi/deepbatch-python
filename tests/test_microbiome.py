from pathlib import Path
import unittest
import warnings

import numpy as np
import pandas as pd

import deepbatch as db
from deepbatch import _microbiome as m
from deepbatch._table import Study

TAXA = [f"t{i}" for i in range(1, 11)]


def table():
    """Invented counts, the random numbers that ConQuR 2.0 drew for them (u_) and its results (original_)."""
    d = pd.read_csv(Path(__file__).parent / "data" / "conqur.csv", index_col=0)
    return d[TAXA], d[["batch", "group", "age"]], d[[f"u_{t}" for t in TAXA]], d[[f"original_{t}" for t in TAXA]]


def quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


class ConqurTests(unittest.TestCase):
    def test_matches_the_original_given_its_random_numbers(self):
        x, obs, u, want = table()
        s = Study(x, obs, obs.batch, ["group", "age"], db.check_design(obs.batch, obs[["group", "age"]]))
        blocks, levels = m._blocks(s, 1), np.arange(1, 200) / 200
        got = np.column_stack([m._conqur(x[t].to_numpy(float), blocks, levels, u[f"u_{t}"].dropna().to_numpy())
                               for t in TAXA])
        apart = np.abs(got - want.to_numpy())
        # The original settles ties between equally good solutions by rounding error, deepbatch by a fixed rule.
        self.assertLess((apart > 0).mean(), 0.04)
        self.assertLessEqual(apart.max(), 4)
        self.assertEqual((apart.max(axis=0) == 0).sum(), 3)

    def test_quantile_fits_are_the_best_possible(self):
        rng = np.random.default_rng(3)
        x, y = np.column_stack((np.ones(50), rng.normal(size=(50, 2)))), rng.gamma(2, 9, 50)
        def loss(coef, tau):
            r = y - x @ coef
            return (r * (tau - (r < 0))).sum()
        for tau, coef in zip((.1, .5, .9), m._quantile_fits(x, y, (.1, .5, .9)).T):
            nearby = min(loss(coef + d, tau) for d in rng.normal(0, .05, (300, 3)))
            self.assertLessEqual(loss(coef, tau), nearby)
            self.assertEqual((np.abs(y - x @ coef) < 1e-9).sum(), 3)

    def test_batch_shrinks_biology_stays_and_nothing_is_random(self):
        obs = pd.DataFrame({"batch": np.repeat(["a", "b", "c"], [50, 40, 30]), "group": np.tile(["x", "y"], 60)})
        shares, gaps = [], []
        for seed in range(3):
            rng = np.random.default_rng(seed)
            level = rng.uniform(1, 5, 25) + (obs.group == "y").to_numpy()[:, None] * np.repeat([1., 0], [5, 20])
            shift = rng.normal(0, .8, (3, 25))[pd.factorize(obs.batch)[0]]
            noise, present = rng.gamma(3, 1 / 3, level.shape), rng.random(level.shape) > .3
            clean, x = (pd.DataFrame(rng.poisson(np.exp(v) * noise) * present) for v in (level, level + shift))
            out = quiet(db.correct_counts, x, obs, method="conqur", protected="group", reference_batch="b",
                        quantiles=49)
            self.assertLess(((out - x)[obs.batch == "b"].abs() > 0).to_numpy().mean(), .05)
            log = [np.log1p(t.astype(float)) for t in (x, out, clean)]
            shares.append([db.fit_batch(t, obs.batch, obs[["group"]]).global_scores.adjusted_batch_share_remaining
                           for t in log[:2]])
            gaps.append([(t[obs.group == "y"].mean() - t[obs.group == "x"].mean())[:5].mean() for t in log[1:]])
        pd.testing.assert_frame_equal(out, quiet(db.correct_counts, x, obs, method="conqur", protected="group",
                                                 reference_batch="b", quantiles=49))
        before, after = np.mean(shares, axis=0)
        self.assertLess(after, before / 4)
        kept, true = np.mean(gaps, axis=0)
        self.assertAlmostEqual(kept / true, 1, delta=.2)

    def test_sparse_taxa_and_wrong_settings_are_reported(self):
        x, obs, *_ = table()
        x = x.assign(rare=[3] + [0] * 60, never=0)
        with self.assertWarnsRegex(UserWarning, "1 of 12 taxa were left as they were"):
            out = db.correct_counts(x, obs, method="conqur", protected="group", reference_batch="y", quantiles=9)
        pd.testing.assert_series_equal(out.rare, x.rare)
        self.assertFalse(out.never.any())
        with self.assertWarnsRegex(UserWarning, "Batch 'x' is the reference"):
            db.correct_counts(x, obs, method="conqur")
        for text, options in (("There is no batch 'q'", dict(reference_batch="q")), ("whole number", dict(quantiles=.5))):
            with self.assertRaisesRegex(ValueError, text):
                db.correct_counts(x, obs, method="conqur", **options)


class PercentileTests(unittest.TestCase):
    def setUp(self):
        self.obs = pd.DataFrame({"batch": ["a"] * 6 + ["b"] * 5, "group": ["control"] * 4 + ["case"] * 2 +
                                 ["control"] * 3 + ["case"] * 2})
        self.x = pd.DataFrame({"f": [.1, .2, .2, .4, .2, .9, 5, 6, 7, 5.5, 1], "g": np.linspace(.5, 1, 11)})

    def test_values_worked_out_by_hand(self):
        out = quiet(db.correct, self.x, self.obs, method="percentile", protected="group").matrix
        np.testing.assert_allclose(out.f, [12.5, 50, 50, 87.5, 50, 100, 100 / 6, 50, 500 / 6, 100 / 3, 0])

    def test_shifts_between_batches_do_not_matter(self):
        moved = self.x.where(self.obs.batch == "a", self.x * 7 + 2)
        pd.testing.assert_frame_equal(quiet(db.correct, self.x, self.obs, method="percentile", protected="group").matrix,
                                      quiet(db.correct, moved, self.obs, method="percentile", protected="group").matrix)

    def test_zeros_are_spread_below_all_other_values(self):
        x = pd.DataFrame({"f": [0, 0, 0, .3, 0, .9, 0, 0, .7, .5, 0], "g": 1.0})
        run = lambda **o: quiet(db.correct, x, self.obs, method="percentile", protected="group", **o).matrix.f
        self.assertEqual(run(spread_zeros=False)[4], 37.5)
        self.assertEqual(run()[3], 87.5)
        self.assertLess(run()[4], 75.1)
        pd.testing.assert_series_equal(run(), run())

    def test_problems_are_named(self):
        def refuse(text, obs=self.obs, **o):
            with self.assertRaisesRegex(ValueError, text):
                quiet(db.correct, self.x, obs, method="percentile", **o)
        refuse("needs group")
        refuse("no level 'healthy'", group="group", control="healthy")
        refuse("There are none in: b", self.obs.assign(group=["control"] * 6 + ["case"] * 5), group="group")
        notes = db.correct(self.x, self.obs, method="percentile", group="group").warnings
        self.assertTrue(any("only 3 controls" in n for n in notes), notes)


if __name__ == "__main__":
    unittest.main()
