import importlib.util
import unittest

import numpy as np
import pandas as pd

import deepbatch as db


def samples(n=40, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"group": np.tile(["case", "control"], n // 2), "sex": np.repeat(["f", "m"], n // 2),
                         "age": r.normal(50, 9, n).round(1), "id": np.arange(n) // 2}, [f"s{i}" for i in range(n)])


class PlanningTests(unittest.TestCase):
    def test_every_sample_is_placed_once_and_groups_are_even(self):
        s = samples()
        p = db.plan_batches(s, size=12, balance=["group", "sex"], qc_every=5)
        self.assertEqual(sorted(p.index[~p.reference]), sorted(s.index))
        self.assertTrue((p.batch.value_counts() <= 12).all())
        self.assertEqual(list(p.order), list(range(1, len(p) + 1)))
        for _, b in p.groupby("batch", sort=False):
            self.assertEqual(list(b.position), list(range(1, len(b) + 1)))
            self.assertTrue(b.reference.iloc[0] and b.reference.iloc[-1])
            self.assertLessEqual(np.diff(np.flatnonzero(b.reference)).max(), 6)
        q = p[~p.reference]
        for c in ("group", "sex"):
            t = pd.crosstab(q.batch, q[c])
            self.assertLessEqual((t.max() - t.min()).max(), 1)
        pd.testing.assert_frame_equal(q[s.columns].loc[s.index].astype(s.dtypes), s)

    def test_seed_and_subjects(self):
        s = samples()
        a, b, c = (db.plan_batches(s, batches=4, balance="group", subject="id", seed=k) for k in (1, 1, 2))
        pd.testing.assert_frame_equal(a, b)
        self.assertNotEqual(list(a.index), list(c.index))
        self.assertTrue((a.groupby("id").batch.nunique() == 1).all())
        self.assertEqual(list(a.batch.value_counts()), [10] * 4)

    def test_more_even_than_chance(self):
        s = samples().assign(group=np.random.default_rng(1).choice(["a", "b", "c"], 40))
        r = np.random.default_rng(0)
        chance = [db.design_efficiency(s.assign(batch=r.permutation(np.arange(40) % 5))).efficiency.min() for _ in range(50)]
        plan = db.plan_batches(s, batches=5, balance="group")
        self.assertGreater(db.design_efficiency(plan).efficiency.min(), np.quantile(chance, 0.95))

    def test_impossible_plans_are_explained(self):
        s = samples()
        for options, message in ((dict(), "either size or batches"), (dict(size=2, qc_every=4), "no room"),
                                 (dict(size=1, subject="id"), "more samples than fit"),
                                 (dict(batches=30, subject="id"), "fewer subjects"),
                                 (dict(batches=2, balance="x"), "not found")):
            with self.assertRaisesRegex(ValueError, message):
                db.plan_batches(s, **options)
        with self.assertRaisesRegex(ValueError, "Rename these columns"):
            db.plan_batches(s.assign(batch=1), batches=2)

    def test_efficiency(self):
        obs = pd.DataFrame({"batch": list("aabb"), "group": list("xyxy")})
        self.assertAlmostEqual(db.design_efficiency(obs).efficiency.iloc[0], 1)
        lost = db.design_efficiency(obs.assign(group=list("xxyy"))).iloc[0]
        self.assertEqual(lost.efficiency, 0)
        self.assertIn("Cannot be compared", lost.meaning)
        # Within a batch, x and y samples give xy / (x + y) units of information.
        uneven = pd.DataFrame({"batch": ["a"] * 8 + ["b"] * 8, "group": ["x"] * 7 + ["y"] * 2 + ["x"] + ["y"] * 6})
        n = pd.crosstab(uneven.batch, uneven.group).to_numpy()
        kept = (n.prod(axis=1) / n.sum(axis=1)).sum() / (n.sum(axis=0).prod() / n.sum())
        self.assertAlmostEqual(db.design_efficiency(uneven).efficiency.iloc[0], kept)

    def test_power(self):
        one = pd.DataFrame({"batch": "a", "group": list("xy") * 10})
        self.assertAlmostEqual(db.group_power(one, 1, 1).power[0], 0.5620066, places=6)  # power.t.test(10, 1, 1)
        got = db.group_power(pd.DataFrame({"batch": list("aabb"), "group": list("xxyy")}), [0, 1], 1)
        self.assertEqual(list(got.power), [0, 0])
        self.assertAlmostEqual(db.group_power(one, 0, 1, alpha=0.01).power[0], 0.01)
        with self.assertRaisesRegex(ValueError, "positive sd"):
            db.group_power(one, 1, 0)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib not installed")
    def test_layout_plot(self):
        p = db.plan_batches(samples(), size=12, balance="group", qc_every=5)
        fig = db.plots.plot_layout(p)
        shown = [a for a in fig.axes if a.get_visible()]
        self.assertEqual(len(shown), p.batch.nunique())
        self.assertEqual(sum(len(a.texts) for a in shown), p.reference.sum())
        db.plots.plot_layout(p, "age")
        with self.assertRaisesRegex(ValueError, "more than 8 values"):
            db.plots.plot_layout(p.assign(id=p.index), "id")


if __name__ == "__main__":
    unittest.main()
