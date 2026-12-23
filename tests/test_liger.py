import contextlib
import importlib.util
import io
import unittest
import warnings

import numpy as np
import pandas as pd

import deepbatch as db


def cells(sizes=(240, 220), genes=120, seed=0):
    """Counts of three cell types in batches that differ by a factor for every gene."""
    r = np.random.default_rng(seed)
    batch = np.repeat([f"donor {i}" for i in range(len(sizes))], sizes)
    kind = r.integers(0, 3, len(batch))
    mu = (r.gamma(2, 1, genes) * np.exp(r.normal(0, 0.9, (3, genes)))[kind]
          * np.exp(r.normal(0, 0.4, (len(sizes), genes)))[pd.factorize(batch)[0]])
    x = pd.DataFrame(r.poisson(mu), index=[f"c{i}" for i in range(len(batch))]).rename(columns=str)
    return x, pd.DataFrame({"batch": batch, "cell_type": kind.astype(str)}, index=x.index)


class RefusalTests(unittest.TestCase):
    def test_what_cannot_work_is_refused(self):
        x, obs = cells((30, 25))
        for text, data, meta in (("raw counts", x + .5, obs), ("at least 20 cells", x[:40], obs[:40]),
                                 ("no counts", x.mul(obs.index != "c3", axis=0), obs)):
            with self.assertRaisesRegex(ValueError, text):
                db.integrate(data, meta, method="liger")


@unittest.skipUnless(importlib.util.find_spec("pyliger"), "pyliger not installed")
class LigerTests(unittest.TestCase):
    def test_equals_pyliger_whatever_the_order_of_the_cells(self):
        import anndata
        import pyliger
        x, obs = cells()
        mixed = np.random.default_rng(1).permutation(len(x))
        state = np.random.get_state()[1].copy()
        seen = io.StringIO()
        with contextlib.redirect_stdout(seen), contextlib.redirect_stderr(seen):
            got = db.integrate(x.iloc[mixed], obs, method="liger", components=8, lam=3.0)
        self.assertEqual(seen.getvalue(), "")
        np.testing.assert_array_equal(np.random.get_state()[1], state)
        parts = []
        for b in obs.batch.iloc[mixed].unique():
            part = x.iloc[mixed][(obs.batch.iloc[mixed] == b).to_numpy()]
            parts.append(anndata.AnnData(part.to_numpy(np.float32), obs=pd.DataFrame(index=part.index.rename("cell")),
                                         var=pd.DataFrame(index=part.columns.rename("gene")), uns={"sample_name": b}))
        with warnings.catch_warnings(), contextlib.redirect_stdout(seen), contextlib.redirect_stderr(seen):
            warnings.simplefilter("ignore")
            out = pyliger.create_liger(parts)
            pyliger.normalize(out)
            pyliger.select_genes(out)
            pyliger.scale_not_center(out)
            pyliger.optimize_ALS(out, k=8, value_lambda=3.0)
            pyliger.quantile_norm(out)
        want = pd.concat([pd.DataFrame(a.obsm["H_norm"], index=a.obs_names) for a in out.adata_list])
        np.testing.assert_allclose(got, want.loc[got.index], atol=1e-12)

    def test_batches_mix_and_types_stay(self):
        x, obs = cells()
        before = db.prepare(x, obs, "scrna", components=10).embedding
        z = db.integrate(x, obs, method="liger", components=10)
        self.assertGreater(db.lisi(z, obs.batch).median(), max(1.6, db.lisi(before, obs.batch).median()))
        self.assertLess(db.lisi(z, obs.cell_type).median(), 1.1)

    def test_small_batches_are_named(self):
        x, obs = cells((230, 60))
        with self.assertWarnsRegex(UserWarning, "Fewer than 200 cells in donor 1"):
            db.integrate(x, obs, method="liger", components=5)


if __name__ == "__main__":
    unittest.main()
