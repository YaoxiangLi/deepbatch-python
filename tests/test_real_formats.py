import importlib.util
import unittest

import numpy as np
import pandas as pd

import deepbatch as db


def has(name):
    return importlib.util.find_spec(name) is not None


class PeakTests(unittest.TestCase):
    def test_merge_peaks(self):
        def study(peaks, rows):
            x = pd.DataFrame(rows, columns=peaks, index=["a", "b"], dtype=float)
            return db.Study(x, pd.DataFrame(index=x.index), pd.DataFrame(index=x.columns), "scatac")
        one = study(["chr1:0-100", "chr1:150-200", "chr2:0-50"], [[1, 2, 3], [4, 5, 6]])
        two = study(["chr1:90-160", "chr1:160-170", "chr3:0-50"], [[1, 1, 9], [2, 0, 9]])
        m = db.merge_peaks([one, two], names=["x", "y"])
        # chr1 peaks chain into one region; chr2 and chr3 occur in one run only.
        self.assertEqual(list(m.matrix.columns), ["chr1:0-200"])
        self.assertEqual(m.matrix.iloc[:, 0].tolist(), [3, 9, 2, 2])
        self.assertEqual(m.obs.batch.tolist(), ["x", "x", "y", "y"])
        with self.assertRaisesRegex(ValueError, "genome build"):
            db.merge_peaks([study(["chr1:0-5"] , [[1], [1]]), study(["chr9:0-5"], [[1], [1]])])

    @unittest.skipUnless(has("h5py"), "h5py not installed")
    def test_10x_h5(self):
        import h5py
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.h5"
            with h5py.File(path, "w") as f:
                g = f.create_group("matrix")
                g["data"], g["indices"], g["indptr"], g["shape"] = [5, 7], [0, 1], [0, 1, 2], [2, 2]
                g["barcodes"] = np.array([b"c1", b"c2"])
                g.create_group("features")
                g["features"]["id"] = np.array([b"chr1:1-2", b"chr1:3-4"])
                g["features"]["feature_type"] = np.array([b"Peaks", b"Peaks"])
            s = db.read_10x_h5(path)
        self.assertEqual(s.data_type, "scatac")
        np.testing.assert_array_equal(s.matrix, [[5, 0], [0, 7]])


class SlowMethodTests(unittest.TestCase):
    @unittest.skipUnless(has("sklearn"), "scikit-learn not installed")
    def test_serrf_removes_shared_drift(self):
        r = np.random.default_rng(0)
        n, p = 120, 15
        obs = pd.DataFrame({"batch": np.repeat(["A", "B"], 60), "order": np.arange(n),
                            "reference": np.arange(n) % 5 == 0}, index=[f"s{i}" for i in range(n)])
        clean = r.normal(0, 0.15, (n, p)) + ~obs.reference.to_numpy()[:, None] * r.normal(0, 0.3, (n, p))
        drift = np.sin(np.arange(n) / 9)[:, None] * r.uniform(0.8, 1.5, p) + (obs.batch == "B").to_numpy()[:, None]
        x = pd.DataFrame(20 + clean + drift, index=obs.index).rename(columns=str)
        err = lambda y: float(((y - y.mean() - clean + clean.mean(0)) ** 2).to_numpy().mean() ** 0.5)
        self.assertLess(err(db.correct(x, obs, method="serrf").matrix), 0.5 * err(x))

    @unittest.skipUnless(has("scvi"), "scvi-tools not installed")
    def test_scvi_returns_an_embedding(self):
        r = np.random.default_rng(0)
        x = pd.DataFrame(r.poisson(3, (80, 30)), index=[f"c{i}" for i in range(80)]).rename(columns=str)
        obs = pd.DataFrame({"batch": list("AB") * 40}, index=x.index)
        z = db.integrate(x, obs, method="scvi", epochs=2, components=5)
        self.assertEqual(z.shape, (80, 5))
        with self.assertRaisesRegex(ValueError, "raw"):
            db.integrate(x + 0.5, obs, method="scvi")


class DriftAndFactorTests(unittest.TestCase):
    def test_qc_spline_follows_drift(self):
        r = np.random.default_rng(1)
        n, p = 120, 20
        t = np.arange(n)
        obs = pd.DataFrame({"batch": np.repeat(["A", "B"], 60), "order": t, "reference": t % 5 == 0},
                           index=[f"s{i}" for i in range(n)])
        clean = r.normal(0, 0.1, (n, p))
        x = pd.DataFrame(20 + clean + np.sin(t / 12)[:, None] * r.uniform(1, 2, p) + (t >= 60)[:, None],
                         index=obs.index).rename(columns=str)
        y = db.correct(x, obs, method="qc_spline").matrix
        self.assertLess(((y - y.mean() - clean + clean.mean(0)) ** 2).to_numpy().mean() ** 0.5, 0.12)
        with self.assertRaisesRegex(ValueError, "five or more"):
            db.correct(x, obs.assign(reference=t % 20 == 0), method="qc_spline")

    def test_curve_forest_with_one_tree_and_known_split(self):
        from deepbatch.methods import _curve_forest
        place = np.array([0, 2, 4, 10, 12, 14])
        y = np.array([0, 0, 0, 1, 1, 1.0])
        curve, _ = _curve_forest(place, y, 16, np.ones((1, 6), int))
        # The only split lies midway between positions 4 and 10.
        np.testing.assert_allclose(curve, np.arange(16) > 7)

    def test_rfsc_and_waveica_follow_drift(self):
        r = np.random.default_rng(3)
        n, p = 160, 40
        t = np.arange(n)
        obs = pd.DataFrame({"batch": np.repeat(["A", "B"], 80), "order": t, "reference": t % 5 == 0}, index=[f"s{i}" for i in t])
        clean = r.normal(0, 0.2, (n, p))
        x = pd.DataFrame(20 + clean + np.outer(np.sin(t / 14) + 1.5 * (t >= 80), r.uniform(0.8, 1.5, p)), index=obs.index).rename(columns=str)
        err = lambda y: float(((y - y.mean() - clean + clean.mean(0)) ** 2).to_numpy().mean() ** 0.5)
        mixed = r.permutation(n)
        for m in ("qc_rfsc", "waveica"):
            y = db.correct(x, obs, method=m).matrix
            self.assertLess(err(y), 0.6 * err(x), m)
            # The order of the rows must not matter.
            again = db.correct(x.iloc[mixed], obs.iloc[mixed], method=m).matrix.loc[x.index]
            np.testing.assert_allclose(again, y, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "run-order"):
            db.correct(x, obs.drop(columns="order"), method="waveica")

    def test_eigenms_recovers_clean_data(self):
        r = np.random.default_rng(4)
        n, p = 40, 300
        obs = pd.DataFrame({"batch": np.arange(n) // 20, "group": np.arange(n) % 2}).astype(str)
        clean = r.normal(0, 1, (n, p))
        x = pd.DataFrame(clean + np.outer(r.normal(size=n), r.normal(0, 1.5, p))).rename(columns=str)
        y = db.correct(x, obs, method="eigenms", protected="group").matrix
        self.assertLess(((y - clean) ** 2).to_numpy().mean(), 0.2 * ((x - clean) ** 2).to_numpy().mean())
        with self.assertRaisesRegex(ValueError, "protected"):
            db.correct(x, obs, method="eigenms")

    def test_sva_removes_hidden_factor_only_when_present(self):
        r = np.random.default_rng(2)
        n, p = 40, 300
        obs = pd.DataFrame({"batch": np.arange(n) % 4 // 2, "group": np.arange(n) % 2}).astype(str)
        noise = r.normal(0, 1, (n, p))
        hidden = np.outer(r.normal(size=n), r.normal(0, 1.5, p))
        y = db.correct(pd.DataFrame(noise + hidden).rename(columns=str), obs, method="sva", protected="group").matrix
        self.assertLess(((y - noise) ** 2).to_numpy().mean(), 0.1 * (hidden ** 2).mean())
        same = pd.DataFrame(noise).rename(columns=str)
        self.assertTrue(db.correct(same, obs, method="sva", protected="group").matrix.equals(same))
        with self.assertRaisesRegex(ValueError, "protected"):
            db.correct(same, obs, method="sva")


if __name__ == "__main__":
    unittest.main()
