import unittest
import warnings

import numpy as np
import pandas as pd

import deepbatch as db


def study(seed=0, n=40, p=120, again=6):
    """Two batches that overlap completely with the group, except for samples that were measured in both."""
    r = np.random.default_rng(seed)
    batch = np.repeat([0, 1], n // 2)
    person, group = np.arange(n), batch.copy()
    person[-again:], group[-again:] = np.arange(again), 0
    own, effect = r.normal(0, 0.5, (n, p)), np.where(np.arange(p) < p // 4, r.normal(0, 1.5, p), 0)
    truth = 8 + own[person] + np.outer(group, effect)
    x = truth + np.outer(batch, r.normal(0, 1, p)) + np.outer(r.normal(0, 0.5, n), r.normal(0, 1, p)) + r.normal(0, 0.2, (n, p))
    names, features = [f"s{i}" for i in range(n)], [f"f{i}" for i in range(p)]
    obs = pd.DataFrame({"batch": np.array(["a", "b"])[batch], "group": group.astype(str),
                        "person": [f"p{i}" for i in person]}, names)
    return pd.DataFrame(x, names, features), pd.DataFrame(truth, names, features), obs


def error(y, truth):
    return np.sqrt(((y - y.mean() - truth + truth.mean()) ** 2).to_numpy().mean())


class RuvTests(unittest.TestCase):
    def setUp(self):
        self.x, self.truth, self.obs = study()
        self.controls = list(self.x)[30:]

    def run_ruv3(self, obs=None, **options):
        return db.correct(self.x, self.obs if obs is None else obs, method="ruv3", **{"replicates": "person", **options})

    def test_replicates_separate_batch_from_biology(self):
        for options in (dict(controls=self.controls), dict()):
            got = self.run_ruv3(**options)
            self.assertLess(error(got.matrix, self.truth), 0.45 * error(self.x, self.truth))
            np.testing.assert_allclose(got.matrix.mean(), self.x.mean())
            self.assertEqual(any("No control features" in w for w in got.warnings), not options)

    def test_shared_references_serve_as_replicates(self):
        obs = self.obs.assign(reference=self.obs.person == "p0")
        named = self.obs.assign(person=np.where(obs.reference, "p0", [f"x{i}" for i in range(len(obs))]))
        got = self.run_ruv3(obs, replicates=None, controls=self.controls, k=1)
        self.assertIn("shared reference samples served", " ".join(got.warnings))
        np.testing.assert_allclose(got.matrix, self.run_ruv3(named, controls=self.controls, k=1).matrix)

    def test_a_missing_value_is_no_replicate(self):
        single = self.obs.person.duplicated(keep=False)
        np.testing.assert_allclose(self.run_ruv3(self.obs.assign(person=self.obs.person.where(single))).matrix,
                                   self.run_ruv3().matrix)

    def test_unusable_studies_are_explained(self):
        inside = self.obs.assign(person=self.obs.batch + (np.arange(40) // 2).astype(str))
        for change, obs, message in (
                (dict(replicates=None), None, "needs `replicates`"), (dict(replicates="who"), None, "not found in obs: who"),
                (dict(replicates="n"), self.obs.assign(n=range(40)), "every sample has its own value"),
                (dict(), inside, "in different batches"), (dict(k=7), None, "at most 6 factors"),
                (dict(k=0), None, "whole number"), (dict(controls=["zz"]), None, "not in the data"),
                (dict(protected="group"), self.obs.assign(group=list("ab") * 20, person=self.obs.person.replace("p1", "p0")),
                 "differ in 'group'")):
            with self.assertRaisesRegex(ValueError, message):
                self.run_ruv3(obs, **change)

    def test_batches_without_a_link_are_named(self):
        x = pd.concat([self.x, self.x.iloc[:5].set_axis([f"t{i}" for i in range(5)])])
        extra = pd.DataFrame({"batch": "c", "group": "0", "person": [f"q{i}" for i in range(5)]}, x.index[-5:])
        got = db.correct(x, pd.concat([self.obs, extra]), method="ruv3", replicates="person")
        self.assertIn("do not link all batches", " ".join(got.warnings))

    def test_counts_lose_the_unwanted_factor(self):
        r = np.random.default_rng(1)
        shift = np.outer(np.repeat([0, 1], 10), r.normal(0, 0.7, 100))
        names = [f"s{i}" for i in range(20)]
        counts = pd.DataFrame(r.poisson(200 * np.exp(shift)), names, [f"g{i}" for i in range(100)])
        obs = pd.DataFrame({"batch": ["a"] * 10 + ["b"] * 10, "group": ["x", "y"] * 10}, names)
        for options in (dict(), dict(replicates="group")):
            out = db.correct_counts(counts, obs, method="ruvseq", controls=list(counts)[:50], **options)
            self.assertTrue((out.dtypes == int).all() and (out >= 0).all(axis=None))
            gap = lambda c: np.log(c.iloc[:10].mean() / c.iloc[10:].mean()).abs().mean()
            self.assertLess(gap(out), 0.1 * gap(counts))
        with self.assertRaisesRegex(ValueError, "needs `controls`"):
            db.correct_counts(counts, obs, method="ruvseq")

    def test_advice_names_the_replicates(self):
        obs = self.obs.assign(group=["x", "y"] * 20)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            advice = db.suggest_methods(obs, "proteomics", protected="group", sample="person").set_index("id")
        self.assertIn('replicates="person"', advice.run_with["ruv3"])


if __name__ == "__main__":
    unittest.main()
