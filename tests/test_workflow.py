import unittest
import numpy as np
import pandas as pd
import deepbatch as db


class WorkflowTests(unittest.TestCase):
    def test_paired_null_on_every_scale(self):
        for scale in ("continuous", "counts", "methylated"):
            sim = db.simulate({"scale": scale, "effect": "null"}, seed=43)
            pd.testing.assert_frame_equal(sim.observed.analysis(), sim.clean.analysis())
            self.assertFalse(sim.affected.any())

    def test_subject_split_and_frozen_methods(self):
        sim = db.simulate({"visits": 2}, seed=32)
        d = sim.observed
        self.assertEqual(d.obs.groupby("subject").test.nunique().max(), 1)
        for method in ("identity", "additive", "combat", "qc_drift", "reference"):
            train = ~d.obs.test
            m = db.fit_correction(d.matrix[train], d.obs[train], method, protected=["group"])
            test = d.matrix[~train]
            y = m.transform(test, d.obs[~train])
            pd.testing.assert_frame_equal(y.iloc[:1], m.transform(test.iloc[:1], d.obs.loc[test.index[:1]]))
        d.obs.loc[d.obs.index[0], "test"] = not d.obs.test.iloc[0]
        with self.assertRaisesRegex(ValueError, "subject"):
            db.benchmark_correction(sim)

    def test_combat_matches_sva(self):
        # sva-devel 123be9b2, ComBat(t(x), batch, model.matrix(~factor(group))).
        d = db.simulate(seed=12).observed
        result = db.fit_correction(d.matrix, d.obs, "combat", protected=["group"]).transform(d.matrix, d.obs)
        expected = [[1.42730952693935,1.0809893694516,-.388770748904359],
                    [1.36957523114369,.766600936776474,.211428630639573],
                    [1.00829374420515,.769614617349531,1.74876591871312]]
        np.testing.assert_allclose(result.iloc[[0,12,42],[0,5,10]], expected, atol=1e-6, rtol=0)

    def test_null_identity_and_registry(self):
        sim = db.simulate({"effect":"null"}, seed=1)
        table = db.benchmark_correction(sim, methods=["identity"])
        self.assertEqual(table.loc[table.metric.eq("counterfactual_rmse"),"estimate"].item(), 0.)
        self.assertEqual(set(db.catalog().query("runnable").id), {"quartet-rna","cellbench","serrf"})
        sim.observed.obs["batch"] = sim.observed.obs.group
        result = db.benchmark_evaluation(sim, protected=["group"], methods=["variance"])
        self.assertIn("ineligible", result.status.values)

