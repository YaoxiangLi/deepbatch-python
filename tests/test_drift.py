import unittest

import numpy as np
import pandas as pd

import deepbatch as db


def run(seed=0, drift=1.0, batches=3, size=24, features=80, hidden=0.0, ordered=False):
    """One long run. Returns values, sample information and the values without batch shifts and drift."""
    r = np.random.default_rng(seed)
    n = batches * size
    obs = pd.DataFrame({"batch": np.repeat([f"b{i}" for i in range(batches)], size), "order": np.arange(n)},
                       [f"s{i}" for i in range(n)])
    obs["group"] = np.tile(["x", "y"], n // 2) if not ordered else np.tile(np.repeat(["x", "y"], size // 2), batches)
    truth = r.normal(size=(n, features)) + hidden * np.outer(r.normal(size=n), r.normal(size=features))
    truth += np.outer(obs.group == "x", r.normal(size=features) * (np.arange(features) < 10))
    place = np.tile(np.linspace(-1, 1, size), batches)
    x = truth + drift * np.outer(place, r.normal(size=features)) + r.normal(size=(batches, features)).repeat(size, 0)
    make = [pd.DataFrame(v, obs.index, [f"f{i}" for i in range(features)]) for v in (x, truth)]
    return make[0], obs, make[1]


def error(y, truth):
    return float((((y - y.mean()) - (truth - truth.mean())) ** 2).to_numpy().mean() ** 0.5)


class DriftTests(unittest.TestCase):
    def test_removes_drift_better_than_shrink_alone(self):
        x, obs, truth = run()
        r, plain = (db.correct(x, obs, method=m, protected="group") for m in ("drift", "shrink"))
        self.assertLess(error(r.matrix, truth), 0.6 * error(plain.matrix, truth))
        self.assertIn("1 shared pattern,", r.warnings[-1])
        mixed = obs.sample(frac=1, random_state=0).index  # Row order must not matter.
        again = db.correct(x.loc[mixed], obs, method="drift", protected="group").matrix.loc[x.index]
        self.assertLess((again - r.matrix).abs().to_numpy().max(), 0.2)

    def test_leaves_biology_that_does_not_follow_the_run(self):
        same = 0
        for seed in range(20):
            x, obs, _ = run(seed, drift=0, hidden=1.5)
            r = db.correct(x, obs, method="drift", protected="group")
            same += r.matrix.equals(db.correct(x, obs, method="shrink", protected="group").matrix)
        self.assertGreaterEqual(same, 17)

    def test_drift_that_partly_follows_the_group_is_removed_with_a_warning(self):
        x, obs, truth = run()
        obs["group"] = np.where(obs.order % 24 + np.random.default_rng(1).normal(0, 7, 72) < 12, "x", "y")
        r, plain = (db.correct(x, obs, method=m, protected="group") for m in ("drift", "shrink"))
        self.assertIn("partly follows", r.warnings[-1])
        self.assertLess(error(r.matrix, truth), 0.7 * error(plain.matrix, truth))

    def test_reports_but_keeps_drift_that_follows_the_group(self):
        x, obs, _ = run(ordered=True)
        r = db.correct(x, obs, method="drift", protected="group")
        self.assertIn("could be biology", r.warnings[-1])
        pd.testing.assert_frame_equal(r.matrix, db.correct(x, obs, method="shrink", protected="group").matrix)

    def test_small_batches_constant_features_and_missing_order(self):
        x, obs, _ = run(size=4)
        r = db.correct(x, obs, method="drift", protected="group")
        self.assertIn("too small", r.warnings[-1])
        x, obs, _ = run()
        x["f3"] = 2.0
        y = db.correct(x, obs, method="drift").matrix
        self.assertTrue((y.f3 == 2).all() and np.isfinite(y).all().all())
        with self.assertRaisesRegex(ValueError, "run-order"):
            db.correct(x, obs.drop(columns="order"), method="drift")


if __name__ == "__main__":
    unittest.main()
