"""Awkward but ordinary input: other column types, unused categories, blanks, large numbers."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

import deepbatch as db
from deepbatch.__main__ import main


def study(features=40):
    d = db.simulate({"batches": 2, "features": features}, seed=1).observed
    return d.matrix, d.obs[["batch", "group"]].copy()


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.s = pd.DataFrame({"group": np.tile(["a", "b"], 20), "batch": np.repeat([1, 2], 20)})
        self.s["cells"] = np.random.default_rng(1).uniform(1, 3, 40)

    def test_units_of_covariates_do_not_matter(self):
        for size in (1, 2e4, 1e9):
            t = self.s.assign(cells=self.s.cells * size)
            np.testing.assert_allclose(db.design_efficiency(t, protected="cells").efficiency,
                                       db.design_efficiency(self.s, protected="cells").efficiency, rtol=1e-8)
            np.testing.assert_allclose(db.design_efficiency(t, group="cells").efficiency,
                                       db.design_efficiency(self.s, group="cells").efficiency, rtol=1e-8)
            np.testing.assert_allclose(db.group_power(t, 0.5 / size, 1, group="cells").power,
                                       db.group_power(self.s, 0.5, 1, group="cells").power, rtol=1e-8)

    def test_large_effects_have_full_power(self):
        power = db.group_power(self.s, np.linspace(0.1, 60, 300), 0.3).power
        self.assertTrue(power.notna().all() and power.is_monotonic_increasing)
        self.assertEqual(power.iloc[-1], 1)

    def test_reference_samples_are_left_out_however_marked(self):
        s = pd.DataFrame({"group": ["a", "b"] * 10 + ["QC"] * 6, "batch": np.tile([1, 2], 13)})
        for mark in ([0] * 20 + [1] * 6, ["false"] * 20 + ["true"] * 6, [False] * 20 + [True] * 6):
            self.assertEqual(db.group_power(s.assign(reference=mark), 1, 1).power.tolist(), [0])

    def test_samples_without_a_subject_are_not_one_person(self):
        s = pd.DataFrame({"subject": ["p1", "p1", None, "", None, "", None, ""]})
        self.assertEqual(db.plan_batches(s, batches=4, subject="subject").batch.nunique(), 4)


class CorrectionTests(unittest.TestCase):
    def test_unused_categories(self):
        x, obs = study()
        odd = obs.assign(group=pd.Categorical(obs.group, ["QC", *obs.group.unique()]))
        plain = obs.assign(group=pd.Categorical(obs.group, obs.group.unique()))
        for method in ("auto", "limma", "shrink"):
            pd.testing.assert_frame_equal(db.correct(x, odd, method=method, protected="group").matrix,
                                          db.correct(x, plain, method=method, protected="group").matrix)
        self.assertFalse((db.detect(x, odd, protected="group", permutations=9).table.status == "ineligible").any())

    def test_a_reference_column_about_something_else(self):
        x, obs = study()
        obs = obs.assign(reference="hg38", order=np.arange(len(obs)))
        self.assertEqual(db.correct(x, obs, protected="group").method, "combat")
        with tempfile.TemporaryDirectory() as d:
            db.report(x, obs, Path(d) / "r.html", protected="group", permutations=9)
            self.assertTrue((Path(d) / "r.html").exists())
        with self.assertRaisesRegex(ValueError, "True or False"):  # Half filled in is a mistake.
            db.correct(x, obs.assign(reference=[True] + [None] * (len(obs) - 1)), protected="group")

    def test_standards(self):
        x, obs = study()
        x = x.assign(f1=2 * x.f0)
        with self.assertRaisesRegex(ValueError, "between 1 and 1"):
            db.correct(x, obs, method="ccmn", protected="group", standards=["f0", "f1"], components=2)
        one = db.correct(x, obs, method="nomis", standards="f0").matrix
        pd.testing.assert_frame_equal(one, db.correct(x, obs, method="nomis", standards=["f0"]).matrix)

    def test_blank_replicates_are_no_set(self):
        x, obs = study()
        name = np.array([""] * len(obs), object)
        for k in range(4):
            name[[k, len(obs) - 1 - k]] = f"s{k}"
        got = [db.correct(x, obs.assign(r=v), method="ruv3", replicates="r").matrix
               for v in (name, np.where(name == "", None, name))]
        pd.testing.assert_frame_equal(*got)


class DetectionTests(unittest.TestCase):
    def test_inputs_are_checked(self):
        x, obs = study()
        gaps = x.mask(np.random.default_rng(0).random(x.shape) < 0.1)
        with self.assertRaisesRegex(ValueError, "unique"):
            db.missing_by_batch(gaps.set_axis(["f0", *x.columns[:-1]], axis=1), obs)
        obs.iloc[0, 1] = np.nan
        for test in (db.missing_by_batch, db.outlier_samples):
            with self.assertRaisesRegex(ValueError, "missing"):
                test(gaps, obs, protected="group")

    def test_pvca_name(self):
        x, obs = study()
        with self.assertRaisesRegex(ValueError, "Rename"):
            db.pvca(x, obs.rename(columns={"group": "residual"}), protected="residual")


class SmallBatchTests(unittest.TestCase):
    def test_spread_test_warns_in_small_batches(self):
        x = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 30)), [f"s{i}" for i in range(20)], [f"f{i}" for i in range(30)])
        for size, warned in ((6, True), (10, False)):
            obs = pd.DataFrame({"batch": ["a"] * size + ["b"] * size}, x.index[:2 * size])
            note = db.detect(x.loc[obs.index], obs, methods=["feature_scale"]).table.note.iloc[0]
            self.assertEqual("fewer than ten" in note, warned)


class SpeedTests(unittest.TestCase):
    def test_few_components_equal_the_full_decomposition(self):
        from deepbatch.presets import _components
        r = np.random.default_rng(0)
        y = r.normal(size=(1100, 25)) @ r.normal(size=(25, 1050)) + r.normal(size=(1100, 1050))
        for z in (y - y.mean(axis=0), y.T - y.T.mean(axis=0)):
            u, s, _ = np.linalg.svd(z, full_matrices=False)
            fast = _components(z, 20)
            np.testing.assert_allclose(np.abs(fast), np.abs(u[:, :20] * s[:20]), atol=1e-6)
            self.assertTrue((fast[np.abs(fast).argmax(0), range(20)] > 0).all())


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.at = Path(self.dir.name)

    def run_command(self, command, *options, out):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            code = main([command, str(self.at / "x.csv"), str(self.at / "o.csv"), *options, "-o", str(self.at / out)])
        self.assertEqual(code, 0)
        return self.at / out

    @unittest.skipUnless(find_spec("sklearn") and find_spec("openpyxl"), "needs scikit-learn and openpyxl")
    def test_seed_and_xlsx(self):
        x, obs = study(12)
        obs["reference"] = np.arange(len(obs)) % 3 == 0
        obs["order"] = np.arange(len(obs))
        x.T.to_csv(self.at / "x.csv")
        obs.to_csv(self.at / "o.csv")
        got = [self.run_command("correct", "--method", "serrf", "--seed", s, out=f"{i}.csv").read_text()
               for i, s in enumerate("112")]
        self.assertEqual(got[0], got[1])
        self.assertNotEqual(got[0], got[2])
        sheet = pd.read_excel(self.run_command("correct", "--method", "limma", out="c.xlsx"), index_col=0)
        np.testing.assert_allclose(sheet, db.correct(x, obs, method="limma").matrix.T)

    def test_zeros_count_as_missing(self):
        x, obs = study()
        x = (2 ** x).mask(np.random.default_rng(0).random(x.shape) < 0.05, 0)
        x.T.to_csv(self.at / "x.csv")
        obs.rename(columns={"batch": "plate"}).to_csv(self.at / "o.csv")
        page = self.run_command("report", "--type", "proteomics", "--batch", "plate", out="r.html").read_text()
        self.assertIn("Missing values</h2>", page)

    def test_prepare_knows_the_batch_column(self):
        x, obs = study()
        x = 2 ** x
        x.loc[obs.batch == obs.batch.iloc[0], x.columns[:8]] = np.nan
        steps = db.prepare(x, obs.rename(columns={"batch": "plate"}), "proteomics", max_missing=0.9, batch="plate").steps
        self.assertIn("missingness differs", " ".join(steps))


if __name__ == "__main__":
    unittest.main()
