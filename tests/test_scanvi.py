import contextlib
import importlib.util
import io
import logging
import random
import unittest
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import deepbatch as db
from deepbatch.integration import INTEGRATION_METHODS

LOGGERS = [logging.getLogger(name) for name in ("scvi", "lightning.pytorch", "lightning.fabric")]


def cells(n=300, genes=100):
    """Counts of three cell types in two batches that differ by a factor for every gene."""
    r = np.random.default_rng(0)
    kind, batch = r.integers(0, 3, n), r.integers(0, 2, n)
    mu = (r.gamma(2, 1, genes) * np.exp(r.normal(0, 0.5, (3, genes)))[kind]
          * np.exp(r.normal(0, 0.4, (2, genes)))[batch])
    x = pd.DataFrame(r.poisson(mu), index=[f"c{i}" for i in range(n)]).rename(columns=str)
    return x, pd.DataFrame({"batch": batch.astype(str), "cell_type": np.array(["B", "T", "NK"])[kind]}, index=x.index)


def embed(x, obs, epochs=1, label_epochs=1, **options):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Batches remain separated")  # Expected after one round of training.
        return db.integrate(x, obs, method="scanvi", cell_type="cell_type", epochs=epochs, label_epochs=label_epochs,
                            **options)


class WithoutTrainingTests(unittest.TestCase):
    def test_list_agrees_with_what_runs(self):
        t = db.list_methods().set_index("id")
        self.assertEqual(set(t.python[list(INTEGRATION_METHODS)]), {"wrapper"})
        self.assertIn("cell_type=None", t.options["scanvi"])
        self.assertNotIn("scanvi", set(db.list_methods("correct", have=["batch"]).id))

    def test_what_cannot_work_is_refused(self):
        x, obs = cells(60)
        with self.assertRaisesRegex(ValueError, "needs `cell_type`"):
            db.integrate(x, obs, method="scanvi")
        with self.assertRaisesRegex(ValueError, "needs `cell_type`"):
            embed(x, obs.drop(columns="cell_type"))
        for only in ("B", "unknown", np.nan):
            with self.assertRaisesRegex(ValueError, "at least two known cell types"):
                embed(x, obs.assign(cell_type=only))
        with self.assertRaisesRegex(ValueError, "more than one batch"):
            embed(x, obs.assign(cell_type=obs.batch))
        with self.assertRaisesRegex(ValueError, "raw"):
            embed(x + 0.5, obs)


@unittest.skipUnless(importlib.util.find_spec("scvi"), "scvi-tools not installed")
class ScanviTests(unittest.TestCase):
    def setUp(self):
        self.x, self.obs = cells()
        self.hidden = np.arange(len(self.x)) % 2 == 1  # Every second cell has no label.
        self.some = self.obs.assign(cell_type=self.obs.cell_type.where(~self.hidden, "unknown"))

    def test_equals_scvi_tools(self):
        import anndata
        import scvi
        logging.disable(logging.WARNING)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.addCleanup(setattr, scvi.settings, "seed", scvi.settings.seed)
        how = dict(accelerator="cpu", enable_progress_bar=False, logger=False)
        scvi.settings.seed = 3
        a = anndata.AnnData(self.x.to_numpy(np.float32), obs=self.some.copy())
        scvi.model.SCVI.setup_anndata(a, batch_key="batch")
        vae = scvi.model.SCVI(a)
        vae.train(max_epochs=3, **how)
        model = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="unknown", labels_key="cell_type")
        model.train(max_epochs=2, **how)
        z = embed(self.x, self.some, epochs=3, label_epochs=2, seed=3)
        np.testing.assert_allclose(z, model.get_latent_representation(), atol=1e-4)

    def test_batches_mix_and_unlabelled_cells_join_their_type(self):
        z = embed(self.x, self.some, epochs=60, label_epochs=40)
        before = db.prepare(self.x, self.obs, "scrna", components=10).embedding
        self.assertLess(db.lisi(before, self.obs.batch).median(), 1.2)
        self.assertGreater(db.lisi(z, self.obs.batch).median(), 1.4)
        kind, batch = self.obs.cell_type.to_numpy(), self.obs.batch.to_numpy()
        for b in "01":  # Nearest cells of the other batch.
            here, there = self.hidden & (batch == b), batch != b
            near = kind[there][cKDTree(z.to_numpy()[there]).query(z.to_numpy()[here], k=15)[1]]
            self.assertGreater((near == kind[here][:, None]).mean(), 0.9)

    def test_repeats_silently_and_leaves_random_numbers_alone(self):
        seen = io.StringIO()
        handler = logging.StreamHandler(seen)
        for g in LOGGERS:
            self.addCleanup(g.setLevel, g.level)
            self.addCleanup(g.removeHandler, handler)
            g.setLevel(logging.INFO)
            g.addHandler(handler)
        random.seed(99)
        np.random.seed(99)
        with warnings.catch_warnings(), contextlib.redirect_stdout(seen), contextlib.redirect_stderr(seen):
            warnings.simplefilter("error")
            one = embed(self.x, self.some)
            two = embed(self.x, self.some.assign(cell_type=self.obs.cell_type.where(~self.hidden)))  # Missing values.
            three = embed(self.x, self.some.replace("unknown", "Unknown"), seed=1)
        self.assertEqual(seen.getvalue(), "")
        self.assertEqual({g.level for g in LOGGERS}, {logging.INFO})
        drawn = random.random(), np.random.random()
        random.seed(99)
        np.random.seed(99)
        self.assertEqual(drawn, (random.random(), np.random.random()))
        pd.testing.assert_frame_equal(one, two)
        self.assertGreater(np.abs(one - three).to_numpy().max(), 0.01)
        self.assertTrue(one.index.equals(self.x.index))

    def test_labels_change_the_result_and_marker_can_be_chosen(self):
        one = embed(self.x, self.some)
        pd.testing.assert_frame_equal(one, embed(self.x, self.some.replace("unknown", "UNKNOWN")))
        # A marker that also comes last in the alphabet, so that scvi-tools numbers the cell types in the same way.
        pd.testing.assert_frame_equal(one, embed(self.x, self.some.replace("unknown", "zz"), unlabeled="zz"))
        swapped = self.some.assign(cell_type=self.some.cell_type.replace({"B": "T", "T": "B"}).where(
            self.obs.batch == "0", self.some.cell_type))
        self.assertGreater(np.abs(one - embed(self.x, swapped)).to_numpy().max(), 0.01)

    def test_last_mini_batch_of_one_cell(self):
        # Training uses 90% of the labelled and of the other cells, in mini-batches of 128.
        for cells_used, labelled in ((143, 143), (143, 72), (200, 143)):  # 129; 65 + 64; 129 labelled + 52.
            meta = self.obs[:cells_used]
            meta = meta.assign(cell_type=meta.cell_type.where(np.arange(cells_used) < labelled, "unknown"))
            self.assertTrue(np.isfinite(embed(self.x[:cells_used], meta).to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
