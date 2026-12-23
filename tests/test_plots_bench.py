import importlib.util
import unittest

import numpy as np
import pandas as pd

import deepbatch as db

HAS_MPL = importlib.util.find_spec("matplotlib") is not None
if HAS_MPL:
    from deepbatch import plots
LOW = ["error", "seconds"]


def table():
    r = np.random.default_rng(0)
    d = pd.DataFrame([(m, c, k) for m in ("none", "limma", "ComBat", "ratio") for c in ("error", "kept", "seconds")
                      for k in range(5)], columns=["method", "criterion", "dataset"])
    return d.assign(value=r.random(len(d)), size=d.dataset * 10)


class Scores(unittest.TestCase):
    def test_ranks_follow_the_published_rule_and_gaps_are_left_out(self):
        d = pd.DataFrame({"method": list("abc") * 2, "criterion": ["error"] * 3 + ["kept"] * 3,
                          "value": [1, 2, 3, 9, np.nan, 5]})
        got = db.rank_scores(d, lower="error")["all"]
        np.testing.assert_allclose(got[list("abc")], [1, 2 / 3, (1 / 3 + 1 / 2) / 2])
        wide = pd.DataFrame({"error": [1, 2, 3], "kept": [9, np.nan, 5], "rank": [3, 2, 1]}, index=list("abc"))
        pd.testing.assert_frame_equal(db.rank_scores(wide, lower="error"), db.rank_scores(d, lower="error"))
        pd.testing.assert_frame_equal(db.rank_scores(wide.rename_axis("method").reset_index(), lower="error"),
                                      db.rank_scores(d, lower="error"))

    def test_wrong_input_is_explained(self):
        with self.assertRaisesRegex(ValueError, "Not a criterion"):
            db.rank_scores(table(), lower="speed")
        with self.assertRaisesRegex(ValueError, "Supply the columns"):
            db.rank_scores(pd.DataFrame({"method": ["a"]}))


@unittest.skipUnless(HAS_MPL, "matplotlib not installed")
class Figures(unittest.TestCase):
    def test_scoreboard_is_darkest_for_the_best_method(self):
        wide = pd.DataFrame({"error": [1.0, 2, 3, 4], "kept": [4.0, 3, np.nan, 1]}, index=list("abcd"))
        fig = plots.plot_scoreboard(wide, lower="error")
        fig.draw_without_rendering()
        dots = [p for p in fig.axes[0].patches if type(p).__name__ == "Circle" and p.radius == 0.38]
        light = {(round(p.center[0]), -round(p.center[1])): sum(p.get_facecolor()[:3]) for p in dots}
        self.assertEqual(len(dots), 7)
        first = [v for (c, _), v in sorted(light.items()) if c == min(light)[0]]
        self.assertEqual(first, sorted(first))
        names = [t.get_text() for t in fig.axes[0].texts]
        self.assertIn("No result; not in the bars", names)
        self.assertLess(names.index("a"), names.index("b"))

    def test_every_figure_draws(self):
        d = table()
        groups = {"error": "Accuracy", "kept": "Accuracy", "seconds": "Use"}
        many = pd.concat([d.assign(method=d.method + str(i)) for i in range(4)])
        for t in (d, many):
            for fig in (plots.plot_scoreboard(t, lower=LOW, groups=groups, families={"none": "None"}, values=True),
                        plots.plot_ranks(t, lower=LOW), plots.plot_scores(t, lower=LOW),
                        plots.plot_robustness(t, "size", criterion="error", lower=LOW)):
                fig.draw_without_rendering()
        plots.plot_scores(d[d.dataset == 0]).draw_without_rendering()
        s = db.simulate({"batches": 3, "features": 40}, seed=2).observed
        plots.plot_scoreboard(db.compare_methods(s.matrix, s.obs, protected="group", repeats=1),
                              lower="batch_left").draw_without_rendering()

    def test_robustness_shows_means_and_asks_for_one_criterion(self):
        d = table()
        fig = plots.plot_robustness(d, "size", criterion="error", lower=LOW)
        want = d[(d.method == "limma") & (d.criterion == "error")].value
        self.assertTrue(any(len(line.get_ydata()) == 5 and np.allclose(line.get_ydata(), want) for line in fig.axes[0].lines))
        for change, message in ((dict(), "Choose a criterion"), (dict(criterion="nope"), "Unknown criterion")):
            with self.assertRaisesRegex(ValueError, message):
                plots.plot_robustness(d, "size", **change)
        with self.assertRaisesRegex(ValueError, "Column not found"):
            plots.plot_robustness(d, "nope", criterion="error")

    def test_gallery_has_one_map_per_method(self):
        s = db.simulate({"batches": 3, "features": 40}, seed=2)
        x, obs = s.observed.matrix, s.observed.obs
        sets = {"Truth": s.clean.matrix, "None": x, "limma": db.correct(x, obs, method="limma").matrix}
        fig = plots.plot_gallery(sets, obs.batch, obs.group, scores={"None": 0.5, "limma": "good"}, ncols=2)
        fig.draw_without_rendering()
        self.assertEqual([a.get_title().strip() for a in fig.axes[:3]], list(sets))
        many = pd.Series([f"run {i % 12}" for i in range(len(x))], index=x.index)
        plots.plot_gallery(sets, many).draw_without_rendering()
        with self.assertRaisesRegex(ValueError, "at least one table"):
            plots.plot_gallery({}, obs.batch)
