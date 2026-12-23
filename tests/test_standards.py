import unittest
import warnings

import numpy as np
import pandas as pd

import deepbatch as db

METHODS = ("standard_mean", "nomis", "ccmn", "bmis")


def study(seed=0, n=48, p=60, leak=0.0):
    """Two sources of unwanted variation that reach six standards and all features in different amounts."""
    r = np.random.default_rng(seed)
    names, standards = [f"s{i}" for i in range(n)], [f"IS{i}" for i in range(6)]
    obs = pd.DataFrame({"batch": np.repeat(["a", "b"], n // 2), "reference": np.arange(n) % 4 == 0}, names)
    obs["group"] = np.where(obs.reference, "qc", np.where(np.arange(n) % 4 == 1, "case", "control"))
    own = np.where(obs.reference, 0, 1)[:, None] * r.normal(0, 0.3, (n, p))
    truth = 20 + own + np.outer(obs.group == "case", r.normal(0, 1, p) * (np.arange(p) < p // 3))
    cause = np.column_stack((r.normal(0, 0.8, n), (obs.batch == "b") * 1.5))
    x = truth + cause @ r.uniform(0.2, 1.2, (2, p)) + r.normal(0, 0.05, (n, p))
    z = 18 + cause @ r.uniform(0.2, 1.2, (2, 6)) + r.normal(0, 0.05, (n, 6)) + leak * np.outer(obs.group == "case", np.ones(6))
    features = [f"f{i}" for i in range(p)]
    return pd.DataFrame(np.hstack((z, x)), names, standards + features), pd.DataFrame(truth, names, features), obs, standards


def error(y, truth):
    d = y[truth.columns] - truth
    return np.sqrt(((d - d.mean()) ** 2).to_numpy().mean())


class StandardTests(unittest.TestCase):
    def setUp(self):
        self.x, self.truth, self.obs, self.standards = study()

    def run_method(self, method, x=None, obs=None, **options):
        return db.correct(self.x if x is None else x, self.obs if obs is None else obs, method=method,
                          **{"standards": self.standards, "protected": "group", **options})

    def test_unwanted_variation_is_removed_and_standards_stay(self):
        before = error(self.x, self.truth)
        for method, most in zip(METHODS, (0.6, 0.35, 0.75, 0.6)):
            got = self.run_method(method)
            self.assertLess(error(got.matrix, self.truth), most * before, method)
            pd.testing.assert_frame_equal(got.matrix[self.standards], self.x[self.standards])
            self.assertIn("Batch labels were not used", " ".join(got.warnings))
        self.assertLess(error(self.run_method("ccmn", components=2).matrix, self.truth), 0.35 * before)

    def test_ccmn_keeps_biology_that_leaks_into_the_standards(self):
        x, truth, obs, _ = study(leak=1.0)
        gap = lambda y: (y[obs.group == "case"].mean() - y[obs.group == "control"].mean())[truth.columns[:20]]
        off = {m: np.abs(gap(self.run_method(m, x, obs, **o).matrix) - gap(truth)).mean()
               for m, o in (("nomis", {}), ("ccmn", {"components": 2}))}
        self.assertLess(off["ccmn"], 0.6 * off["nomis"])

    def test_bmis_matches_as_worked_out_by_hand(self):
        qc = [True] * 3 + [False] * 2
        x = pd.DataFrame({"A": [1, 2, 4, 1, 2], "B": [4, 4, 4, 8, 4], "like_A": [10, 20, 40, 30, 10],
                          "steady": [7, 7, 7, 9, 7.5]}, [f"s{i}" for i in range(5)], dtype=float)
        obs = pd.DataFrame({"batch": list("aabbb"), "reference": qc}, x.index)
        out = 2 ** db.correct(np.log2(x), obs, method="bmis", standards=["A", "B"]).matrix
        np.testing.assert_allclose(out["like_A"], x["like_A"] / x["A"] * 2)  # The mean of A is 2.
        np.testing.assert_allclose(out["steady"], x["steady"])
        none = db.correct(np.log2(x), obs, method="bmis", standards=["B"], min_gain=0.0)
        self.assertIn("0 of 3 features", " ".join(none.warnings))

    def test_unusable_studies_are_explained(self):
        flat = self.x.assign(IS1=5.0)
        for method, options, message in (
                *((m, dict(standards=None), "needs `standards`") for m in METHODS),
                ("nomis", dict(standards=["zz"]), "not in the data"), ("ccmn", dict(standards=["IS0"]), "at least 2"),
                ("ccmn", dict(protected=()), "needs protected covariates"), ("ccmn", dict(components=9), "between 1 and 6"),
                ("ccmn", dict(x=flat), "same value in all samples"), ("nomis", dict(standards=list(self.x)), "All features"),
                ("nomis", dict(x=self.x[:8], obs=self.obs[:8].assign(batch=list("ab") * 4)), "three more samples"),
                ("bmis", dict(obs=self.obs.assign(reference=False)), "three pooled QC samples")):
            with self.assertRaisesRegex(ValueError, message):
                self.run_method(method, **options)

    def test_advice_lists_them_when_standards_are_known(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            advice = db.suggest_methods(self.obs, "metabolomics", protected="group", standards=self.standards)
            plain = db.suggest_methods(self.obs, "metabolomics", protected="group")
        self.assertLessEqual(set(METHODS), set(advice.id))
        self.assertFalse(set(METHODS) & set(plain.id))
        self.assertIn("standards=standards", advice.set_index("id").run_with["bmis"])


if __name__ == "__main__":
    unittest.main()
