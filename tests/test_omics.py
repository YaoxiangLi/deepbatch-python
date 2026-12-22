import importlib.util
from pathlib import Path
import unittest
import warnings

import numpy as np
import pandas as pd

import deepbatch as db

DATA = Path(__file__).with_name("data")


def has(name):
    return importlib.util.find_spec(name) is not None


class ReaderTests(unittest.TestCase):
    def test_maxquant(self):
        s = db.read_maxquant(DATA / "maxquant.txt")
        self.assertEqual(list(s.matrix.index), ["A1", "B1"])
        self.assertEqual(list(s.matrix.columns), ["P1", "P3"])
        self.assertTrue(np.isnan(s.matrix.loc["B1", "P1"]))
        with self.assertRaisesRegex(ValueError, "iBAQ"):
            db.read_maxquant(DATA / "maxquant.txt", quantity="iBAQ")

    def test_diann(self):
        s = db.read_diann(DATA / "diann.tsv")
        self.assertEqual(list(s.matrix.index), ["A1", "B1"])
        self.assertEqual(s.matrix.loc["B1", "P3"], 4000)
        self.assertEqual(s.features.loc["P1", "Genes"], "GA")

    def test_msdial_skips_summary_columns(self):
        s = db.read_msdial(DATA / "msdial.txt")
        self.assertEqual(list(s.matrix.index), ["Q1", "S1", "S2"])
        self.assertEqual(list(s.obs.reference), [True, False, False])
        self.assertEqual(list(s.obs.batch), ["1", "1", "2"])
        self.assertTrue(np.isnan(s.matrix.loc["S2", "0"]))

    def test_table_with_metadata(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "x.csv").write_text("id,a,b\ng1,1,2\ng1,3,4\n")
            (d / "m.csv").write_text("sample,batch\nb,2\na,1\n")
            s = db.read_table(d / "x.csv", d / "m.csv")
            self.assertEqual(list(s.obs.batch), [1, 2])
            self.assertEqual(list(s.matrix.columns), ["g1", "g1_2"])
            (d / "m.csv").write_text("sample,batch\na,1\n")
            with self.assertRaisesRegex(ValueError, "No metadata"):
                db.read_table(d / "x.csv", d / "m.csv")

    @unittest.skipUnless(has("anndata"), "anndata not installed")
    def test_anndata(self):
        from anndata import AnnData
        from scipy.sparse import csr_matrix
        a = AnnData(csr_matrix(np.eye(3)), obs=pd.DataFrame({"batch": list("aab")}, index=list("xyz")))
        s = db.from_anndata(a, data_type="scrna")
        np.testing.assert_array_equal(s.matrix, np.eye(3))
        self.assertEqual(list(s.obs.batch), list("aab"))


class PresetTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.obs = pd.DataFrame({"batch": list("AB") * 20}, index=[f"s{i}" for i in range(40)])
        self.counts = pd.DataFrame(r.poisson(r.gamma(0.7, 8, 80), (40, 80)), index=self.obs.index).rename(columns=str)

    def test_every_preset_gives_a_finite_matrix(self):
        beta = self.counts / (self.counts.max().max() + 1)
        for kind in db.PRESETS:
            x = beta if kind == "methylation" else self.counts
            out = db.prepare(x, self.obs, kind)
            self.assertTrue(np.isfinite(out.matrix.to_numpy()).all(), kind)
            self.assertTrue(out.steps)
            db.detect(out.matrix, out.obs, permutations=19)

    def test_wrong_scale_is_refused(self):
        for kind in ("rnaseq", "scrna", "microbiome"):
            with self.assertRaisesRegex(ValueError, "counts"):
                db.prepare(self.counts + 0.5, self.obs, kind)
        with self.assertRaisesRegex(ValueError, "beta"):
            db.prepare(self.counts, self.obs, "methylation")

    def test_imputed_values_can_be_restored(self):
        x = (self.counts + 1.0).copy()
        x.iloc[0, 0] = 0
        for how in ("feature_min", "knn"):
            p = db.prepare(x, self.obs, "metabolomics", impute=how)
            self.assertEqual(int(p.missing.to_numpy().sum()), 1)
            back = p.restore_missing(db.correct(p.matrix, p.obs).matrix)
            self.assertTrue(np.isnan(back.iloc[0, 0]))
        self.assertNotIn("0", db.prepare(x, self.obs, "metabolomics", impute="none").matrix)


class WrapperTests(unittest.TestCase):
    @unittest.skipUnless(has("inmoose"), "inmoose not installed")
    def test_combat_seq_matches_inmoose(self):
        from inmoose.pycombat import pycombat_seq
        d = db.simulate({"scale": "counts", "features": 40}, seed=1).observed
        direct = np.asarray(pycombat_seq(d.matrix.to_numpy().T, d.obs.batch.astype(int).to_numpy())).T
        np.testing.assert_array_equal(db.correct_counts(d.matrix, d.obs), np.round(direct))

    @unittest.skipUnless(has("harmonypy"), "harmonypy not installed")
    def test_harmony_mixes_or_warns(self):
        r = np.random.default_rng(1)
        b, t = np.tile([0, 1], 150), np.repeat([0, 1, 2], 100)
        obs = pd.DataFrame({"batch": b.astype(str)}, index=[f"c{i}" for i in range(300)])
        z = r.normal(size=(300, 8)) + 8 * np.eye(8)[t]
        near = pd.DataFrame(z + b[:, None] * r.normal(0, 0.8, 8), index=obs.index).rename(columns=str)
        far = pd.DataFrame(z + b[:, None] * 60, index=obs.index).rename(columns=str)
        self.assertGreater(db.lisi(db.integrate(near, obs), obs.batch).median(), 1.7)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            db.integrate(far, obs)
        self.assertTrue(any("remain separated" in str(w.message) for w in seen))


if __name__ == "__main__":
    unittest.main()
