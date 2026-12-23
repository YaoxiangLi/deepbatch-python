"""ComBat settings, reComBat and longitudinal ComBat. The quoted numbers come from the original tools."""
import unittest

import numpy as np
import pandas as pd

import deepbatch as db

COVARIATES = ["group", "visit", "age", "smoker"]
OVERLAP = ["group", "site", "age", "smoker"]


def repeated(seed=9, features=20):
    """Samples of 14 subjects, some of whom change batch, with and without the batch effect. Site follows from batch."""
    r = np.random.default_rng(seed)
    who, visit = np.repeat(np.arange(14), 3), np.tile(np.arange(3), 14)
    batch = (who % 5 // 2 + visit * (who % 3 == 0)) % 3
    obs = pd.DataFrame({"batch": np.array(["x", "y", "z"])[batch], "subject": who, "visit": visit,
                        "group": np.where(who % 2, "case", "Control"), "age": r.integers(30, 70, 14)[who],
                        "smoker": (r.random(14) < .5)[who], "site": np.where(batch == 0, "north", "South")},
                       index=[f"s{i}" for i in range(42)])
    subject, effect = r.normal(10, 1, features) + r.normal(0, 1, (14, features)), r.normal(0, .7, features)
    biology, noise = subject[who] + np.outer(who % 2, effect), r.normal(0, .4, (42, features))
    x = biology + r.normal(0, 1, (3, features))[batch] + noise * r.uniform(.6, 1.5, (3, features))[batch]
    x, clean = (pd.DataFrame(v, obs.index, [f"f{i}" for i in range(features)]).round(6) for v in (x, biology + noise))
    return x, clean, obs


class CombatTests(unittest.TestCase):
    def setUp(self):
        self.x, self.clean, self.obs = repeated()

    def correct(self, method, protected=COVARIATES, obs=None, **settings):
        return db.correct(self.x, self.obs if obs is None else obs, method=method, protected=protected, **settings)

    def assert_values(self, y, expected):
        """Samples s0, s1 and s2 are from three batches. The original tools stop their iteration at 1e-4."""
        np.testing.assert_allclose(y.iloc[:3, [0, 7, 19]], expected, atol=2e-5, rtol=0)

    def error(self, y):
        return np.sqrt(((y - y.mean() - self.clean + self.clean.mean()) ** 2).to_numpy().mean())

    def test_settings_match_sva(self):
        # sva 3.58.0, ComBat(t(x), batch, model.matrix(~group + visit + age + smoker), ...).
        for settings, expected in (
                (dict(reference_batch="y"), [[10.017139, 9.840687, 11.124461], [11.107994, 9.811244, 10.643456],
                                             [10.897857, 10.555034, 11.455931]]),
                (dict(mean_only=True), [[9.634064, 10.094671, 11.067112], [11.008850, 9.735946, 10.641439],
                                        [11.166536, 10.062049, 11.804631]]),
                (dict(parametric=False), [[9.787495, 9.946543, 11.157535], [10.888931, 9.937166, 10.645843],
                                          [10.821211, 10.359077, 11.331848]]),
                (dict(reference_batch="y", mean_only=True, parametric=False),
                 [[9.809870, 9.728703, 11.191562], [11.107994, 9.811244, 10.643456],
                  [10.908178, 10.711379, 11.575079]])):
            with self.subTest(settings):
                self.assert_values(self.correct("combat", **settings).matrix, expected)

    def test_settings_hold_for_new_samples(self):
        old = self.obs.visit < 2
        for settings in (dict(reference_batch="y"), dict(mean_only=True), dict(parametric=False)):
            fit = db.fit_correction(self.x[old], self.obs[old], "combat", protected=["group", "age"], **settings)
            y = fit.transform(self.x, self.obs)
            pd.testing.assert_frame_equal(y[old], db.correct(self.x[old], self.obs[old], method="combat",
                                                             protected=["group", "age"], **settings).matrix)
            pd.testing.assert_frame_equal(y[-1:], fit.transform(self.x[-1:], self.obs[-1:]))
            self.assertLess(self.error(y), .6 * self.error(self.x))
            if "reference_batch" in settings:
                pd.testing.assert_frame_equal(y[self.obs.batch == "y"], self.x[self.obs.batch == "y"], check_exact=True)
            if "mean_only" in settings:
                self.assertLess((self.x - y).groupby(self.obs.batch).std().to_numpy().max(), 1e-9)

    def test_reference_batch_with_means_of_exactly_zero(self):
        # No prior can be estimated from such means, and none is needed. sva stops with an error.
        r = np.random.default_rng(1)
        obs = pd.DataFrame({"batch": np.repeat(["a", "b"], 8)})
        for _ in range(20):
            half = r.integers(1, 9, (4, 5))
            x = pd.DataFrame(np.vstack((half, -half, r.normal(9, 3, (8, 5))))).rename(columns=str)
            y = db.correct(x, obs, method="combat", reference_batch="a").matrix
            pd.testing.assert_frame_equal(y[:8], x[:8], check_exact=True)
            self.assertLess(abs(y[8:].mean()).max(), .5 * abs(x[8:].mean()).min())

    def test_a_batch_with_one_sample_needs_mean_only(self):
        keep = (self.obs.batch != "z") | (self.obs.index == "s2")
        x, obs = self.x[keep], self.obs[keep]
        with self.assertRaisesRegex(ValueError, "Set mean_only=True"):
            db.correct(x, obs, method="combat")
        y = db.correct(x, obs, method="combat", mean_only=True).matrix
        self.assertLess(abs(y.loc["s2"] - y.mean()).mean(), abs(x.loc["s2"] - x.mean()).mean())
        with self.assertRaisesRegex(ValueError, "reference batch needs at least two samples"):
            db.correct(x, obs, method="combat", mean_only=True, reference_batch="z")
        with self.assertRaisesRegex(ValueError, "'w' is not in the data. The batches are: x, y, z"):
            db.correct(x, obs, method="combat", mean_only=True, reference_batch="w")

    def test_nonparametric_priors_work_in_large_batches(self):
        # The likelihoods of 2000 samples are too small for a computer number, unless their logarithms are used.
        r = np.random.default_rng(0)
        x = pd.DataFrame(r.normal(0, 1, (4000, 6)) + r.normal(0, 1, (2, 6)).repeat(2000, axis=0)).rename(columns=str)
        obs = pd.DataFrame({"batch": np.repeat(["a", "b"], 2000)}, index=x.index)
        y = db.correct(x, obs, method="combat", parametric=False).matrix
        self.assertTrue(np.isfinite(y).all(axis=None))

    def test_recombat_matches_the_original(self):
        # reComBat 0.1.4, model="ridge", alpha=1e-9, on centred features and standardised age.
        for settings, expected in (
                ({}, [[9.451421, 10.143560, 11.007010], [11.153757, 9.586659, 10.798080],
                      [11.179051, 10.222218, 11.729510]]),
                (dict(penalty=.5), [[9.462609, 10.135481, 11.005545], [11.178894, 9.589341, 10.793877],
                                    [11.183806, 10.164952, 11.715125]]),
                (dict(reference_batch="y"), [[9.714232, 10.118220, 10.959208], [11.107994, 9.811244, 10.643456],
                                             [10.922632, 10.547248, 11.451741]]),
                (dict(parametric=False), [[9.415866, 10.248008, 10.898307], [11.075338, 9.585345, 10.726598],
                                          [11.144910, 10.495804, 11.547614]])):
            with self.subTest(settings):
                self.assert_values(self.correct("recombat", OVERLAP, **settings).matrix, expected)

    def test_recombat_runs_where_combat_refuses(self):
        with self.assertRaisesRegex(ValueError, "cannot separate batch from the protected covariates.*'recombat'"):
            self.correct("combat", OVERLAP)
        r = self.correct("recombat", OVERLAP)
        self.assertTrue(any("rests on the penalty" in w for w in r.warnings))
        self.assertLess(self.error(r.matrix), .6 * self.error(self.x))
        np.testing.assert_allclose(self.correct("recombat", OVERLAP, penalty=0).matrix, r.matrix, atol=1e-6)
        fit = db.fit_correction(self.x, self.obs, "combat", protected=OVERLAP, penalty=1e-9)
        pd.testing.assert_frame_equal(fit.transform(self.x[5:6], self.obs[5:6]), r.matrix[5:6])
        # The level of a feature must not leak into the covariates, and the units of age must not matter.
        for x, obs in ((self.x + 1000, self.obs), (self.x, self.obs.assign(age=self.obs.age * 365.25 + 1e4))):
            y = db.correct(x, obs, method="recombat", protected=OVERLAP).matrix
            np.testing.assert_allclose(y - x, r.matrix - self.x, atol=1e-4)

    def test_recombat_equals_combat_when_the_data_decide(self):
        case = self.obs.group == "case"
        obs = self.obs.assign(arm=np.where(case, "drug", "placebo"), dose=5. * case)
        combat = self.correct("combat", ["group", "age"]).matrix
        for protected in (["group", "age"], ["arm", "group", "age", "dose"]):
            r = self.correct("recombat", protected, obs)
            pd.testing.assert_frame_equal(r.matrix, combat, atol=1e-6)
            self.assertFalse(any("rests on the penalty" in w for w in r.warnings))
        with self.assertRaisesRegex(ValueError, "repeat each other"):
            self.correct("combat", ["arm", "group"], obs)

    def test_how_covariates_are_stored_does_not_matter(self):
        obs = self.obs.assign(group=pd.Categorical(self.obs.group, ["other", "case", "Control"]),
                              site=pd.Categorical(self.obs.site, ["north", "other", "South"]),
                              smoker=self.obs.smoker.astype(str), age=self.obs.age.astype("Int64"))
        for method, protected in (("combat", COVARIATES), ("recombat", OVERLAP), ("longcombat", COVARIATES)):
            same, y = (self.correct(method, protected, o).matrix for o in (self.obs, obs))
            pd.testing.assert_frame_equal(y, same)

    def test_longcombat_matches_the_original(self):
        # longCombat 0.0.0.90000 with lme4 1.1.37.
        for protected, expected in (
                (COVARIATES, [[10.455816, 9.920512, 11.103867], [10.572549, 9.650981, 10.792930],
                              [10.575551, 10.421244, 11.512701]]),
                ([], [[10.462718, 9.945903, 11.106853], [10.551572, 9.649789, 10.808956],
                      [10.538416, 10.382172, 11.485017]])):
            self.assert_values(self.correct("longcombat", protected).matrix, expected)

    def test_longcombat_uses_the_repeats(self):
        combat, longcombat = (self.error(self.correct(m).matrix) for m in ("combat", "longcombat"))
        self.assertLess(combat, .6 * self.error(self.x))
        self.assertLess(longcombat, .8 * combat)
        who = self.obs.rename(columns={"subject": "patient"}).assign(patient=lambda o: o.patient.map("p{}".format))
        pd.testing.assert_frame_equal(self.correct("longcombat", obs=who, subject="patient").matrix,
                                      self.correct("longcombat").matrix)

    def test_longcombat_refuses_designs_without_an_answer(self):
        for change, protected, message in (
                (dict(subject=None), [], "needs a complete column"),
                (dict(subject=range(42)), [], "more than one sample. Without them, use 'combat'"),
                (dict(), ["subject"], "Leave 'subject' out"),
                (dict(), ["site"], "cannot tell batch and the protected covariates apart"),
                (dict(batch=self.obs.batch.where(self.obs.index != "s0", "w")), [], "two samples in every batch"),
                (dict(subject=self.obs.batch), [], "more repeated samples")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.correct("longcombat", protected, self.obs.assign(**change))
        with self.assertRaisesRegex(ValueError, "needs a complete column"):
            self.correct("longcombat", subject="donor")

    def test_features_without_spread_stay_as_they_are(self):
        self.x["f3"], self.x["f4"] = 0., 7.
        self.x.loc[self.obs.batch == "x", "f5"] = 9.
        for method, still in (("combat", ["f3", "f4", "f5"]), ("recombat", ["f3", "f4"]), ("longcombat", ["f3", "f4"])):
            y = self.correct(method).matrix
            np.testing.assert_allclose(y[still], self.x[still], atol=1e-12)
            self.assertTrue(np.isfinite(y).all(axis=None))

    def test_features_left_alone_are_reported(self):
        d = db.simulate({"batches": 2, "features": 20}, seed=1).observed
        x = d.matrix.copy()
        x.loc[d.obs.batch == d.obs.batch.iloc[0], x.columns[:3]] = 0.0
        got = db.correct(x, d.obs, method="combat", protected="group")
        self.assertIn("ComBat left 3 of 20 features", " ".join(got.warnings))
        pd.testing.assert_frame_equal(got.matrix.iloc[:, :3], x.iloc[:, :3])
        self.assertNotIn("ComBat left", " ".join(db.correct(d.matrix, d.obs, method="combat").warnings))


if __name__ == "__main__":
    unittest.main()
