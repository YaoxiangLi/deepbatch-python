import importlib.util
import unittest

import numpy as np
import pandas as pd
from scipy.stats import levene

import deepbatch as db
from deepbatch.detection import DETECT_ALL
from deepbatch.integration import COUNT_METHODS, INTEGRATION_METHODS
from deepbatch.methods import CORRECT_METHODS

HAS_MPL = importlib.util.find_spec("matplotlib") is not None


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.sim = db.simulate({"batches": 3, "confounding": 0.4, "features": 60}, seed=5)
        self.x, self.obs = self.sim.observed.matrix, self.sim.observed.obs

    def test_detect_runs_every_method(self):
        obs = self.obs.assign(order=range(len(self.obs)), sample=[i // 2 for i in range(len(self.obs))])
        out = db.detect(self.x, obs, protected="group", methods="all", permutations=99)
        self.assertTrue(out.detected)
        self.assertEqual(set(out.table.status), {"ok"})

    def test_multibatch_permanova_matches_partial_ss(self):
        # One stratum: the permutation R2 is the ordinary batch share of variation.
        p = db.permutation_tests(self.x, self.obs.batch, permutations=9)
        self.assertAlmostEqual(p.permanova_r2, db.fit_batch(self.x, self.obs.batch).global_scores.batch_share_total)

    def test_brown_forsythe_matches_scipy(self):
        groups = [self.x[self.obs.batch == b] for b in self.obs.batch.unique()]
        expected = [levene(*[g[c] for g in groups], center="median").pvalue for c in self.x]
        np.testing.assert_allclose(db.feature_scale_tests(self.x, self.obs.batch).p_value, expected)

    def test_corrections_reduce_error_and_keep_shape(self):
        clean = self.sim.clean.matrix
        base = ((self.x - clean) ** 2).to_numpy().mean()
        skip = {"ruvg", "quantile", "none",  # Those below have their own tests.
                "serrf", "neuroharmonize", "cytonorm", "cycombine", "percentile", "ruv3", "standard_mean", "nomis", "ccmn", "bmis"}
        for m in set(CORRECT_METHODS) - skip:
            obs = self.obs
            if m in ("waveica", "qc_rfsc"):
                with self.assertRaisesRegex(ValueError, "restarts"):
                    db.correct(self.x, obs, method=m)
                obs = obs.assign(order=obs.sort_values(["batch", "order"]).assign(i=range(len(obs))).i)
            if m == "longcombat":
                obs = obs.assign(subject=np.arange(len(obs)) // 2)
            out = db.correct(self.x, obs, method=m, protected="group")
            self.assertTrue(out.matrix.columns.equals(self.x.columns))
            self.assertLess(((out.matrix - clean) ** 2).to_numpy().mean(), base, m)

    def test_confounded_design_is_refused_without_references(self):
        obs = self.obs.assign(group=self.obs.batch)
        self.assertEqual(db.check_design(obs.batch, obs[["group"]]).status, "confounded")
        with self.assertRaisesRegex(ValueError, "fully confounded"):
            db.correct(self.x, obs.drop(columns="reference"), protected="group")
        self.assertEqual(db.correct(self.x, obs, protected="group").method, "ratio")

    @unittest.skipUnless(importlib.util.find_spec("neuroHarmonize"), "neuroHarmonize not installed")
    def test_smooth_covariates_are_kept(self):
        s = db.simulate({"batches": 3, "features": 30}, seed=1).observed
        r = np.random.default_rng(1)
        obs = s.obs.assign(age=r.uniform(20, 80, len(s.obs)))
        curve = ((obs.age - 50) / 15) ** 2
        x = s.matrix.add(curve, axis=0)
        y = db.correct(x, obs, method="neuroharmonize", protected=["group", "age"]).matrix
        self.assertGreater(np.corrcoef(y.mean(axis=1), curve)[0, 1], 0.95)
        self.assertLess(db.batch_classifier(y, obs.batch).balanced_accuracy,
                        db.batch_classifier(x, obs.batch).balanced_accuracy)
        with self.assertRaisesRegex(ValueError, "use 'combat'"):
            db.correct(x, obs, method="neuroharmonize", protected="group")

    @unittest.skipUnless(importlib.util.find_spec("cytonormpy"), "cytonormpy not installed")
    def test_cytonorm_aligns_batches_within_cell_types(self):
        r = np.random.default_rng(2)
        n = 3000
        kind, batch, ref = r.integers(0, 3, n), np.repeat(["a", "b"], n // 2), np.tile([True, False], n // 2)
        clean = r.normal(0, 0.4, (n, 5)) + r.normal(3, 1.5, (3, 5))[kind]
        x = pd.DataFrame(clean + (batch == "b")[:, None] * r.normal(0, 0.4, 5), index=[f"c{i}" for i in range(n)])
        obs = pd.DataFrame({"batch": batch, "reference": ref}, index=x.index)
        y = db.correct(x, obs, method="cytonorm").matrix
        def gap(d):
            return (d[batch == "a"].groupby(kind[batch == "a"]).mean() -
                    d[batch == "b"].groupby(kind[batch == "b"]).mean()).abs().to_numpy().mean()
        self.assertLess(gap(y), 0.4 * gap(x))
        self.assertGreater(np.corrcoef(y.to_numpy().ravel(), clean.ravel())[0, 1], 0.97)
        with self.assertRaisesRegex(ValueError, "reference cells"):
            db.correct(x[:60], obs[:60].assign(batch=batch[[0, -1]].repeat(30)), method="cytonorm")

    @unittest.skipUnless(importlib.util.find_spec("bbknn"), "bbknn not installed")
    def test_batch_balanced_neighbors_link_batches(self):
        r = np.random.default_rng(3)
        obs = pd.DataFrame({"batch": np.repeat(["a", "b"], 60)}, index=[f"c{i}" for i in range(120)])
        z = pd.DataFrame(r.normal(size=(120, 5)) + 50 * (obs.batch == "b").to_numpy()[:, None], index=obs.index)
        g = db.batch_balanced_neighbors(z, obs)
        self.assertEqual(g.shape, (120, 120))
        self.assertGreater(g[:60, 60:].nnz, 0)

    def test_run_order_jumps_classifier_and_replicates(self):
        r = np.random.default_rng(0)
        obs = pd.DataFrame({"batch": np.repeat(["a", "b", "c"], 20), "order": np.arange(60),
                            "sample": np.tile(np.arange(20), 3).astype(str)}, index=[f"s{i}" for i in range(60)])
        noise = pd.DataFrame(r.normal(size=(60, 40)), index=obs.index)
        x = noise + r.normal(size=(3, 40)).repeat(20, axis=0)
        mixed = obs.sample(frac=1, random_state=1).index  # Row order must not matter.
        jumps = db.change_points(x.loc[mixed], obs.order.loc[mixed])
        self.assertEqual(list(jumps.after_run), [19, 39])
        self.assertEqual(len(db.change_points(noise, obs.order)), 0)
        self.assertGreater(db.batch_classifier(x, obs.batch).balanced_accuracy, 0.9)
        self.assertLess(db.batch_classifier(noise, obs.batch).balanced_accuracy, 0.55)
        self.assertEqual(db.hidden_factors(x, obs.batch).factors, 2)
        self.assertGreater(db.hidden_factors(x, obs.batch).batch_r2, 0.8)
        good = pd.DataFrame(np.tile(r.normal(0, 3, (20, 40)), (3, 1)), index=obs.index) + noise
        self.assertAlmostEqual(db.replicate_icc(good, obs["sample"]).icc.median(), 0.9, delta=0.04)
        self.assertGreater(db.signal_to_noise(good, obs["sample"]), 5)
        self.assertLess(abs(db.signal_to_noise(noise, obs["sample"])), 2)
        table = db.detect(x, obs.drop(columns="sample"), methods=["icc", "snr"]).table
        self.assertEqual(set(table.status), {"ineligible"})

    def test_shrinkage_aligns_spread_only_where_it_differs(self):
        from deepbatch._shrinkage import _shrink, shrunken_offsets
        s = db.simulate({"batches": 2, "effect": "null", "features": 200}, seed=4).observed
        cov, b = s.obs[["group"]], s.obs.batch
        shift, _ = shrunken_offsets(s.matrix, b, cov)
        plain = s.matrix - shift.loc[b.tolist()].to_numpy()
        self.assertLess(np.abs(_shrink(s.matrix, b, cov) - plain).to_numpy().max(), 0.1)
        x = s.matrix.copy()
        wide = (b == "1").to_numpy()
        x[wide] = x[wide].mean() + 2 * (x[wide] - x[wide].mean())
        y = _shrink(x, b, cov)
        def within(d, keep):  # The method leaves group differences as they are.
            return (d[keep] - d[keep].groupby(s.obs.group[keep]).transform("mean")).var().mean()
        self.assertGreater(within(x, wide) / within(x, ~wide), 3)
        ratio = within(y, wide) / within(y, ~wide)
        self.assertTrue(0.75 < ratio < 1.33, ratio)
        # Training values applied to the training samples themselves change nothing.
        pd.testing.assert_frame_equal(y, _shrink(x, b, cov, (x, b, cov)))

    def test_shrinkage_leaves_null_data_nearly_unchanged(self):
        n = db.simulate({"effect": "null", "features": 300}, seed=2).observed
        change = {m: np.abs(db.correct(n.matrix, n.obs, method=m, protected="group").matrix - n.matrix).to_numpy().mean()
                  for m in ("limma", "shrink")}
        self.assertLess(change["shrink"], 0.35 * change["limma"])

    def test_shrinkage_is_not_misled_by_a_few_noisy_features(self):
        from deepbatch._shrinkage import worth_correcting
        r = np.random.default_rng(0)
        obs = pd.DataFrame({"batch": np.repeat(list("abcd"), 8)}, [f"s{i}" for i in range(32)])
        truth = pd.DataFrame(r.normal(0, 0.1, (32, 60)), obs.index, [f"f{i}" for i in range(60)])
        truth.iloc[:, :5] *= 100
        x = truth + r.normal(0, 0.5, (4, 60)).repeat(8, axis=0)
        y = db.correct(x, obs, method="shrink").matrix
        def error(d):
            return ((d - d.mean() - truth + truth.mean()).iloc[:, 5:] ** 2).to_numpy().mean() ** 0.5
        self.assertLess(error(y), 0.15 * error(x))
        self.assertTrue(worth_correcting(x, obs.batch))
        self.assertFalse(worth_correcting(truth, obs.batch))
        # Units hardly matter: a feature in other units gets nearly the same correction in these units.
        scaled = db.correct(x * np.arange(1, 61), obs, method="shrink").matrix / np.arange(1, 61)
        self.assertLess((scaled - y).abs().to_numpy().max(), 0.05 * x.to_numpy().std())

    def test_shrinkage_leaves_unaffected_features_alone(self):
        r = np.random.default_rng(1)
        obs = pd.DataFrame({"batch": np.repeat(list("ab"), 20), "group": list("xy") * 20}, [f"s{i}" for i in range(40)])
        x = pd.DataFrame(r.normal(size=(40, 300)), obs.index, [f"f{i}" for i in range(300)])
        x.iloc[20:, :15] += 3
        change = (db.correct(x, obs, method="shrink", protected="group").matrix - x).iloc[20:].mean().abs()
        self.assertGreater(change[:15].min(), 0.8)
        self.assertLess(change[15:].mean(), 0.05)
        combat = (db.correct(x, obs, method="combat", protected="group").matrix - x).iloc[20:].mean().abs()
        self.assertGreater(combat[15:].mean(), 0.1)

    def test_shrinkage_copes_with_tiny_batches_and_constant_features(self):
        r = np.random.default_rng(2)
        obs = pd.DataFrame({"batch": list("aabbbc"), "group": list("xyxyxx")}, [f"s{i}" for i in range(6)])
        x = pd.DataFrame(r.normal(size=(6, 30)), obs.index, [f"f{i}" for i in range(30)])
        x["f3"] = 7.0
        y = db.correct(x, obs, method="shrink", protected="group").matrix
        self.assertTrue(np.isfinite(y).all().all() and (y.f3 == 7).all())
        moved = x + 9 * (obs.batch == "a").to_numpy()[:, None]
        shift, _ = db.shrunken_offsets(moved, obs.batch, obs[["group"]])
        self.assertTrue((shift.loc["a"].drop("f3") > 3).all())
        with self.assertRaises(ValueError):
            db.correct(x, obs.assign(group=obs.batch), method="shrink", protected="group")

    def test_auto_uses_shrink_and_warns_without_a_batch_effect(self):
        def run(effect, seed):
            d = db.simulate({"effect": effect, "batches": 3, "features": 100}, seed=seed).observed
            r = db.correct(d.matrix, d.obs, protected="group")
            pd.testing.assert_frame_equal(r.matrix, db.correct(d.matrix, d.obs, method=r.method, protected="group").matrix)
            return r.method, any("too weak to matter" in w for w in r.warnings)
        null, dense = [run("null", i) for i in range(20)], [run("dense", i) for i in range(5)]
        self.assertEqual({m for m, _ in null + dense}, {"shrink"})
        self.assertGreaterEqual(np.mean([w for _, w in null]), 0.9)
        self.assertFalse(any(w for _, w in dense))

    def test_auto_works_where_combat_cannot(self):
        keep = (self.obs.batch != self.obs.batch.iloc[0]) | (np.arange(len(self.obs)) == 0)
        for x, obs in ((self.x[keep], self.obs[keep]), (self.x.iloc[:, :1], self.obs)):
            with self.assertRaises(ValueError):
                db.correct(x, obs, method="combat", protected="group")
            result = db.correct(x, obs, protected="group")
            self.assertEqual(result.method, "shrink")
            self.assertTrue(np.isfinite(result.matrix).all(axis=None))

    def test_auto_mentions_drift_only_where_it_can_run(self):
        def notes(obs):
            return " ".join(db.correct(self.x, obs, protected="group").warnings)
        obs = self.obs.drop(columns="reference", errors="ignore").assign(order=range(len(self.obs)))
        self.assertGreaterEqual(obs.batch.value_counts().max(), 10)
        self.assertIn("'drift' may also remove", notes(obs))
        self.assertNotIn("'drift'", notes(obs.drop(columns="order")))
        tied = obs.assign(group=obs.batch, reference=obs.groupby("batch").cumcount() < 3)
        self.assertNotIn("'drift'", notes(tied))

    def test_undeclared_materials_hide_a_batch_effect_and_are_flagged(self):
        r = np.random.default_rng(3)
        kind = np.tile(np.arange(4), 12)
        batch = np.repeat(["a", "b", "c"], 16)
        x = r.normal(0, 3, (4, 80))[kind] + r.normal(0, 0.5, (3, 80)).repeat(16, axis=0) + r.normal(0, 0.2, (48, 80))
        x = pd.DataFrame(x, index=[f"s{i}" for i in range(48)])
        obs = pd.DataFrame({"batch": batch, "material": kind.astype(str)}, index=x.index)
        hidden, declared = db.correct(x, obs), db.correct(x, obs, protected="material")
        self.assertTrue(any("protect those columns too" in w for w in hidden.warnings))
        self.assertFalse(any("protect those columns too" in w for w in declared.warnings))
        self.assertEqual({hidden.method, declared.method}, {"shrink"})

    def test_options_reach_the_method_and_unknown_ones_are_refused(self):
        controls = list(self.x.columns[:9])
        one, three = (db.correct(self.x, self.obs, method="ruvg", controls=controls, k=k).matrix for k in (1, 3))
        self.assertFalse(np.allclose(one, three))
        with self.assertRaisesRegex(TypeError, "no option control. Its options: controls, k"):
            db.correct(self.x, self.obs, method="ruvg", control=["f1"])
        with self.assertRaisesRegex(TypeError, "Its options: none"):
            db.correct(self.x, self.obs, method="limma", k=2)
        self.assertIn("trees=200", db.list_methods().set_index("id").options["serrf"])

    def test_own_function_as_method(self):
        def mine(data, batch, protected):
            return data - data.groupby(batch).transform("mean")
        r = db.correct(self.x, self.obs, method=mine, protected="group")
        pd.testing.assert_frame_equal(r.matrix, mine(self.x, self.obs.batch, None))
        self.assertEqual(r.method, "mine")
        with self.assertRaisesRegex(ValueError, "same samples and features"):
            db.correct(self.x, self.obs, method=lambda data, batch, protected: data.to_numpy()[1:])

    def test_reference_flags_given_as_text(self):
        text = self.obs.assign(reference=np.where(self.obs.reference, "TRUE", "False"))
        pd.testing.assert_frame_equal(db.correct(self.x, text, method="ratio").matrix,
                                      db.correct(self.x, self.obs, method="ratio").matrix)
        with self.assertRaisesRegex(ValueError, "must hold True or False"):
            db.correct(self.x, self.obs.assign(reference="QC"), method="ratio")

    def test_quantile_equalises_distributions(self):
        y = np.sort(db.correct(self.x, self.obs, method="quantile").matrix.to_numpy(), axis=1)
        np.testing.assert_allclose(y, np.tile(y[0], (len(y), 1)))

    def test_registry(self):
        t = db.list_methods()
        self.assertTrue(t.id.is_unique)
        runs = set(t[(t.task == "correct") & (t.python != "absent")].id)  # bbknn has its own function.
        self.assertEqual(runs, {"bbknn", *CORRECT_METHODS, *COUNT_METHODS, *INTEGRATION_METHODS})
        native = set(t[(t.task == "detect") & (t.python == "native")].id)
        self.assertEqual(native, set(DETECT_ALL) | {"qc_metrics", "missing_by_batch", "outlier_samples"})
        self.assertNotIn("qc_drift", set(db.list_methods("correct", have=["batch"]).id))

    @unittest.skipUnless(HAS_MPL, "matplotlib not installed")
    def test_report_is_self_contained_and_escapes(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "r.html"
            db.report(self.x, self.obs, path, protected="group", title="<script>x</script>", permutations=49,
                      steps=["log2 <scale>"])
            text = path.read_text()
        self.assertNotIn("<script", text)
        self.assertNotIn("skipped", text)
        self.assertNotIn('src="http', text)
        self.assertIn("Methods text", text)
        self.assertIn("log2 &lt;scale&gt;", text)


if __name__ == "__main__":
    unittest.main()
