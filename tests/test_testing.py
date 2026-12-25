import unittest

import numpy as np
import pandas as pd

import deepbatch as db


def study(seed=0, sizes=((9, 3), (3, 9), (6, 6)), features=400, shift=1.0, effect=0.0, changed=0):
    """Batches of given numbers of controls and cases, with a batch shift in every feature."""
    r = np.random.default_rng(seed)
    obs = pd.DataFrame([(f"b{i}", g) for i, pair in enumerate(sizes) for g, n in zip(("control", "case"), pair)
                        for _ in range(n)], columns=["batch", "group"])
    obs.index = [f"s{i}" for i in range(len(obs))]
    x = r.normal(size=(len(obs), features)) * r.uniform(0.3, 3, features)
    x += r.normal(0, shift, (len(sizes), features))[pd.factorize(obs.batch)[0]] * x.std(axis=0)
    x[(obs.group == "case").to_numpy(), :changed] += effect * x.std(axis=0)[:changed]
    return pd.DataFrame(x, obs.index, [f"f{i}" for i in range(features)]), obs


class TestingTests(unittest.TestCase):
    def test_false_positives_stay_near_five_percent(self):
        kept, corrected = [], []
        for seed in range(30):
            x, obs = study(seed)
            kept.append((db.test_groups(x, obs).p_value < 0.05).mean())
            y = db.correct(x, obs, method="combat", protected="group").matrix
            corrected.append((db.test_groups(y, obs.assign(batch="one")).p_value < 0.05).mean())
        self.assertTrue(0.04 < np.mean(kept) < 0.06, np.mean(kept))
        self.assertGreater(np.mean(corrected), 0.07)  # What the function is there to avoid.

    def test_more_power_than_fixed_batches_when_groups_are_uneven(self):
        from scipy.stats import t
        x, obs = study(3, sizes=((8, 1), (1, 8), (7, 2)), shift=0.3, effect=1.5, changed=100)
        design = pd.get_dummies(obs.batch, dtype=float).assign(case=(obs.group == "case").astype(float)).to_numpy()
        y, df = x.iloc[:, :100].to_numpy(), len(x) - design.shape[1]
        inverse = np.linalg.inv(design.T @ design)
        coefficients = inverse @ design.T @ y
        noise = ((y - design @ coefficients) ** 2).sum(axis=0) / df
        fixed = 2 * t.sf(np.abs(coefficients[-1]) / np.sqrt(noise * inverse[-1, -1]), df)
        found = db.test_groups(x, obs, contrast=("case", "control"))
        self.assertGreater((found.p_value[:100] < 0.05).sum(), (fixed < 0.05).sum())
        self.assertLess((found.p_value[100:] < 0.05).mean(), 0.09)
        self.assertGreater(found.estimate[:100].mean(), 0)

    def test_one_batch_without_steadying_is_the_ordinary_test(self):
        from scipy.stats import ttest_ind
        x, obs = study(1, sizes=((8, 8),), features=1)
        found = db.test_groups(x, obs, contrast=("case", "control")).iloc[0]
        case = obs.group == "case"
        plain = ttest_ind(x.f0[case], x.f0[~case])
        self.assertAlmostEqual(found.t, plain.statistic, places=8)
        self.assertAlmostEqual(found.p_value, plain.pvalue, places=8)

    def test_contrasts_trends_and_covariates(self):
        x, obs = study(2, effect=2, changed=20)
        a = db.test_groups(x, obs, contrast=("case", "control"))
        b = db.test_groups(x, obs, contrast=("control", "case"))
        np.testing.assert_allclose(a.estimate, -b.estimate)
        np.testing.assert_allclose(a.p_value, b.p_value)
        self.assertEqual(db.test_groups(x, obs).attrs["contrast"], "control - case")
        mixed = obs.sample(frac=1, random_state=0)  # Row order must not matter.
        np.testing.assert_allclose(db.test_groups(x, mixed).p_value, a.p_value)
        r = np.random.default_rng(0)
        obs = obs.assign(age=r.uniform(20, 80, len(obs)), third=["u", "v", "w"] * (len(obs) // 3))
        x["f399"] += 0.2 * obs.age
        self.assertEqual(db.test_groups(x, obs, "age").p_value.idxmin(), "f399")
        self.assertLess(db.test_groups(x, obs, protected="age").loc["f399", "standard_error"],
                        a.loc["f399", "standard_error"] * 2)
        with self.assertRaisesRegex(ValueError, "contrast"):
            db.test_groups(x, obs, "third")
        self.assertEqual(len(db.test_groups(x, obs, "third", contrast=("w", "u"))), 400)

    def test_stops_or_returns_nothing_where_no_test_is_possible(self):
        x, obs = study(4)
        x["f0"] = 5.0
        found = db.test_groups(x, obs)
        self.assertTrue(np.isnan(found.p_value.iloc[0]) and np.isnan(found.bh_q.iloc[0]))
        self.assertTrue(found.p_value[1:].notna().all())
        for wrong, words in ((obs.assign(group=obs.batch), "confounded"), (obs.assign(group=np.nan), "no group"),
                             (obs.drop(columns="group"), "not found")):
            with self.assertRaisesRegex(ValueError, words):
                db.test_groups(x, wrong, contrast=("b0", "b1") if words == "confounded" else None)


if __name__ == "__main__":
    unittest.main()
