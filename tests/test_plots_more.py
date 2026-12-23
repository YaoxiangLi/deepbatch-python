import importlib.util
from pathlib import Path
import re
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

import deepbatch as db

HAS_MPL = importlib.util.find_spec("matplotlib") is not None
if HAS_MPL:
    from deepbatch import _plots_more as more, plots


def two_groups(n=40, p=200, seed=0, confounded=False):
    """Two batches with a shift, and a group difference in the first 40 features; the groups are unbalanced."""
    r = np.random.default_rng(seed)
    names = [f"s{i}" for i in range(n)]
    batch = np.repeat([0, 1], n // 2)
    group = batch if confounded else (np.arange(n) % (n // 2) < np.where(batch == 0, 0.7, 0.3) * n // 2).astype(int)
    truth = np.r_[np.tile([2.0, -2.0], 20), np.zeros(p - 40)]
    x = r.normal(8, 1, p) + r.normal(0, 0.5, (n, p)) + np.outer(group, truth) + np.outer(batch, r.normal(0, 2, p))
    obs = pd.DataFrame({"batch": np.array(["A", "B"])[batch], "group": np.array(["control", "case"])[group]}, index=names)
    return pd.DataFrame(x, names, [f"f{i}" for i in range(p)]), obs


@unittest.skipUnless(HAS_MPL, "matplotlib not installed")
class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = db.simulate({"batches": 3, "features": 60}, seed=2).observed
        cls.x, cls.obs = s.matrix, s.obs[["batch", "group"]].assign(age=np.arange(len(s.obs)) * 1.5)
        cls.after = db.correct(cls.x, cls.obs, method="limma", protected="group").matrix


class Distributions(Case):
    def test_shapes_draw_with_few_and_many_batches_and_missing_values(self):
        many = pd.Series([f"run number {i % 14}" for i in range(len(self.x))], index=self.x.index)
        holes = self.x.mask(np.random.default_rng(0).random(self.x.shape) < 0.2)
        for labels in (self.obs.batch, many):
            for data, after in ((self.x, None), (self.x, self.after), (holes, None)):
                plots.plot_violin(data, labels, after).draw_without_rendering()
                for rows in ("sample", "batch"):
                    plots.plot_ridges(data, labels, after, rows=rows).draw_without_rendering()

    def test_violin_marks_median_and_quartiles(self):
        ax = plots.plot_violin(self.x, self.obs.batch).axes[0]
        first = self.x[self.obs.batch == self.obs.batch.iloc[0]].to_numpy()
        low, high = ax.collections[1].get_segments()[0][:, 1]
        np.testing.assert_allclose([low, ax.lines[1].get_ydata()[0], high], np.percentile(first, [25, 50, 75]))
        self.assertAlmostEqual(ax.lines[0].get_ydata()[0], np.median(self.x))

    def test_curve_is_the_kernel_density_of_r(self):
        r = np.random.default_rng(1)
        for v in (r.normal(size=300), r.gamma(1, 3, 500), np.round(r.normal(5, 2, 400))):
            grid = np.linspace(v.min(), v.max(), 256)
            q = np.percentile(v, [25, 75])
            h = 0.9 * min(v.std(ddof=1), (q[1] - q[0]) / 1.34) * len(v) ** -0.2
            exact = np.exp(-0.5 * ((grid[:, None] - v) / h) ** 2).sum(1) / (len(v) * h * np.sqrt(2 * np.pi))
            np.testing.assert_allclose(more._curve(v, grid), exact, atol=0.003 * exact.max())

    def test_ridges_are_thinned_and_ordered_by_batch(self):
        fig = plots.plot_ridges(self.x, self.obs.batch, max_rows=10)
        shown = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        self.assertEqual(len(shown), 10)
        self.assertIn(f"10 of {len(self.x)} samples shown", fig._supxlabel.get_text())
        codes = pd.factorize(self.obs.batch)[0]
        order = codes[self.x.index.get_indexer(shown)]
        self.assertTrue((np.diff(order) >= 0).all() and set(order) == set(codes))

    def test_unusable_values_are_explained(self):
        empty = self.x.copy()
        empty.iloc[0] = np.nan
        with self.assertRaisesRegex(ValueError, "fewer than two measured values"):
            plots.plot_ridges(empty, self.obs.batch)
        with self.assertRaisesRegex(ValueError, "do not vary"):
            plots.plot_ridges(self.x * 0, self.obs.batch)
        with self.assertRaisesRegex(ValueError, "rows must be"):
            plots.plot_ridges(self.x, self.obs.batch, rows="feature")

    def test_long_names_are_shortened_but_stay_distinct(self):
        names = [f"plate_2024_{i}_operator_A_instrument_with_a_long_name" for i in range(12)]
        short = more._short(names)
        self.assertEqual(len(set(short)), 12)
        self.assertLess(max(map(len, short)), 45)
        self.assertEqual(more._short(["a", "b", "a"]), ["a", "b", "a"])


class Maps(Case):
    def test_nmds_recovers_a_map_from_the_order_of_distances(self):
        from scipy.spatial.distance import cdist
        true = np.random.default_rng(3).normal(size=(40, 2)) * [2, 1]
        d = cdist(true, true) ** 3  # Only the order of the distances is kept.
        got, stress = more._nmds(d, plots._pcoa(d)[0])
        self.assertLess(stress, 0.01)
        near = cdist(got, got)[np.triu_indices(40, 1)]
        self.assertGreater(np.corrcoef(near, cdist(true, true)[np.triu_indices(40, 1)])[0, 1], 0.999)

    def test_nmds_stress_is_kruskals_stress_one(self):
        from scipy.spatial.distance import pdist, squareform
        d = squareform(pdist(self.x.to_numpy()[:25]))
        got, stress = more._nmds(d, plots._pcoa(d)[0])
        gap = pdist(got)[np.argsort(pdist(self.x.to_numpy()[:25]))]
        blocks = []  # Pool neighbours that go down, one at a time.
        for v in gap:
            blocks.append([v, 1])
            while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
                (a, n), (b, m) = blocks[-2:]
                blocks[-2:] = [[(a * n + b * m) / (n + m), n + m]]
        fit = np.repeat(*np.array(blocks).T.tolist()[:1], [n for _, n in blocks])
        self.assertAlmostEqual(stress, np.sqrt(((gap - fit) ** 2).sum() / (gap ** 2).sum()), places=8)
        start = plots._pcoa(d)[0]
        self.assertLess(stress, more._nmds(d, start, iterations=1)[1])

    def test_nmds_prints_its_stress_and_warns(self):
        noise = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 80)), index=[f"s{i}" for i in range(60)])
        labels = pd.Series(["A", "B"] * 30, index=noise.index)
        with self.assertWarnsRegex(UserWarning, "Above 0.2, positions on the map are unreliable"):
            fig = plots.plot_embedding(noise, labels, noise, method="nmds")
        self.assertRegex(fig.axes[1].get_title("left"), r"After correction \(stress 0\.[23]\d\)")
        apart = noise + 1000 * (labels == "B").to_numpy()[:, None]
        with self.assertWarnsRegex(UserWarning, "almost zero"):
            plots.plot_embedding(apart, labels, method="nmds")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            plots.plot_embedding(noise.iloc[:, :3] * [4, 3, 1], labels, method="nmds")

    def test_distances_and_their_limits(self):
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            plots.plot_embedding(self.x - 100, self.obs.batch, method="nmds", distance="bray")
        with self.assertRaisesRegex(ValueError, "distance must be"):
            plots.plot_embedding(self.x, self.obs.batch, method="pcoa", distance="cosine")
        big = pd.DataFrame(np.zeros((2001, 2)))
        with self.assertRaisesRegex(ValueError, "too slow above 2000"):
            plots.plot_embedding(big, pd.Series("A", index=big.index), method="nmds")
        with self.assertRaisesRegex(ValueError, "same values"):
            plots.plot_embedding(self.x * 0, self.obs.batch, method="nmds")
        a, b = (plots.plot_embedding(2 ** self.x, self.obs.batch, **k).axes[0].get_xlabel() for k in (
            dict(method="bray"), dict(method="pcoa", distance="bray")))
        self.assertEqual(a, b)


class CombatPrior(Case):
    def test_estimates_follow_the_definition(self):
        x, obs = two_groups()
        levels, shift, spread = more._combat_estimates(x, obs, "batch", ["group"])
        self.assertEqual(levels, ["A", "B"])
        group = (obs.group == "case").to_numpy(float)
        for j in (0, 1, 150):
            y = x.iloc[:, j].to_numpy()
            design = np.column_stack([obs.batch == "A", obs.batch == "B", group]).astype(float)
            a, b, g = np.linalg.solve(design.T @ design, design.T @ y)
            sd = np.sqrt(((y - design @ [a, b, g]) ** 2).mean())
            z = (y - (a + b) / 2 - g * group) / sd
            for i, batch in enumerate(levels):
                part = z[(obs.batch == batch).to_numpy()]
                np.testing.assert_allclose([shift[i, j], spread[i, j]], [part.mean(), part.var(ddof=1)], atol=1e-10)

    def test_priors_are_fitted_by_moments_and_drawn(self):
        from scipy.stats import invgamma
        x, obs = two_groups()
        fig = plots.plot_combat_prior(x, obs, "batch", "group", target="B")
        self.assertIn("Shifts in batch B", fig.axes[0].get_title("left"))
        _, shift, spread = more._combat_estimates(x, obs, "batch", ["group"])
        shape, rate = map(float, re.search(r"shape ([\d.]+), rate ([\d.]+)", fig.axes[2].lines[1].get_label()).groups())
        prior = invgamma(shape, scale=rate)
        self.assertAlmostEqual(prior.mean(), spread[1].mean(), places=1)
        self.assertAlmostEqual(prior.var(), spread[1].var(ddof=1), places=1)
        dots = fig.axes[1].collections[0].get_offsets()
        np.testing.assert_allclose(dots[:, 1], np.sort(shift[1]))
        # Shifts drawn from a normal distribution follow the line; shifts with two values do not.
        self.assertLess(np.abs(dots[:, 0] - dots[:, 1]).max() / shift[1].std(), 0.8)

    def test_unusable_designs_are_refused(self):
        x, obs = two_groups(confounded=True)
        with self.assertRaisesRegex(ValueError, "can be separated"):
            plots.plot_combat_prior(x, obs, "batch", "group")
        one = obs.assign(batch=["C"] + list(obs.batch[1:]))
        with self.assertRaisesRegex(ValueError, "two samples in every batch"):
            plots.plot_combat_prior(x, one, "batch")
        with self.assertRaisesRegex(ValueError, "Unknown batch 'Z'"):
            plots.plot_combat_prior(x, obs, "batch", target="Z")
        with self.assertRaisesRegex(ValueError, "two features that vary"):
            plots.plot_combat_prior(x.iloc[:, :3] * [1, 0, 0], obs, "batch")


class Contrast(Case):
    def read(self, x, obs, after, **options):
        """What the text in the corner of each panel says: correlation, lost, gained, sign changes."""
        fig = plots.plot_contrast(x, obs, "batch", "group", after, **options)
        fig.draw_without_rendering()
        text = {ax.get_title("left"): ax.texts[-1].get_text() for ax in fig.axes}
        return {k: [float(n) for n in re.findall(r"-?\d+\.?\d*", v)] for k, v in text.items()}, fig

    def test_differences_equal_a_t_test(self):
        from scipy.stats import ttest_ind
        x, obs = two_groups()
        d, q = more._difference(x, obs, "group", [], "case", "control")
        t = ttest_ind(x[obs.group == "case"], x[obs.group == "control"])
        np.testing.assert_allclose(d, x[obs.group == "case"].mean() - x[obs.group == "control"].mean(), atol=1e-10)
        np.testing.assert_allclose(q, db.detection.bh(t.pvalue), rtol=1e-6, atol=1e-300)

    def test_a_correction_that_keeps_biology_lies_on_the_line(self):
        x, obs = two_groups()
        after = db.correct(x, obs, method="limma", protected="group").matrix
        found, _ = self.read(x, obs, after)
        r, lost, gained, flips, _ = found["Batch in the model"]
        self.assertEqual([r, lost, flips], [1, 0, 0])
        self.assertLess(found["Batch ignored"][0], 0.95)  # The batch effect that was removed.
        before = more._difference(x, obs, "group", ["batch"], "case", "control")[0]
        np.testing.assert_allclose(more._difference(after, obs, "group", [], "case", "control")[0], before, atol=1e-8)

    def test_lost_and_invented_biology_show(self):
        x, obs = two_groups()
        known = db.correct(x, obs, method="limma", protected="group").matrix
        group = (obs.group == "case").to_numpy(float)[:, None]
        truth = np.r_[np.tile([2.0, -2.0], 20), np.zeros(160)]
        lost, _ = self.read(x, obs, known - group * truth)
        self.assertGreaterEqual(lost["Batch in the model"][1], 38)
        made = known + group * np.r_[np.zeros(150), np.full(50, 3.0)]
        gained, fig = self.read(x, obs, made)
        self.assertGreaterEqual(gained["Batch in the model"][2], 48)
        turned, _ = self.read(x, obs, known - 2 * group * truth)
        self.assertGreaterEqual(turned["Batch in the model"][4], 38)
        self.assertGreaterEqual(int(fig.axes[1].texts[0].get_text()[1:]), 150)  # The largest change is named first.

    def test_rounding_noise_in_constant_features_is_not_significant(self):
        x, obs = two_groups()
        x["still"] = 7.7
        noisy = x.copy()
        noisy["still"] += 4e-15 * (obs.group == "case").to_numpy()
        d, q = more._difference(noisy, obs, "group", ["batch"], "case", "control")
        self.assertEqual(d["still"] if hasattr(d, "index") else d[-1], 0)
        self.assertTrue(np.isnan(q[-1]))
        self.read(x, obs, noisy)

    def test_groups_covariates_and_designs(self):
        x, obs = two_groups()
        obs["age"] = np.linspace(20, 70, len(obs))
        after = db.correct(x, obs, method="limma", protected=["group", "age"]).matrix
        found, fig = self.read(x, obs, after.iloc[::-1, ::-1], protected="age", target="control", baseline="case")
        self.assertEqual(found["Batch in the model"][0], 1)
        self.assertIn("control minus case", fig.axes[0].get_xlabel())
        mixed, o = two_groups(confounded=True)
        only, fig = self.read(mixed, o, mixed - mixed.groupby(o.batch).transform("mean"))
        self.assertEqual(list(only), ["Batch ignored"])
        self.assertIn("cannot be separated", fig._supxlabel.get_text())
        for message, call in (
                ("two different groups", dict(target="nope")), ("two different groups", dict(target="case", baseline="case"))):
            with self.assertRaisesRegex(ValueError, message):
                plots.plot_contrast(x, obs, "batch", "group", after, **call)
        with self.assertRaisesRegex(ValueError, "not a measurement"):
            plots.plot_contrast(x, obs, "batch", "age", after)
        with self.assertRaisesRegex(ValueError, "same samples and features"):
            plots.plot_contrast(x, obs, "batch", "group", after.iloc[1:])


@unittest.skipUnless(importlib.util.find_spec("plotly"), "plotly not installed")
class Interactive(Case):
    def test_map_shows_every_sample_once_per_panel(self):
        for size in (2, 3):
            fig = plots.plot_interactive(self.x, self.obs, "group", self.after, dimensions=size)
            seen = [t for f in fig.data for t in f.text]
            self.assertEqual(sorted(seen), sorted(2 * more._hover(self.obs, ["group", "batch", "age"])))
        scores = db.detection.pca_scores(self.x, 3)[0]
        first = fig.data[0]
        rows = [re.match("<b>(.*?)</b>", t)[1] for t in first.text]
        np.testing.assert_allclose(np.column_stack([first.x, first.y, first.z]), scores.loc[rows])
        self.assertEqual({f.legendgroup for f in fig.data}, set(self.obs.group))
        self.assertEqual(sum(f.showlegend for f in fig.data), self.obs.group.nunique())

    def test_numbers_missing_values_and_markup(self):
        obs = self.obs.assign(note=np.where(np.arange(len(self.x)) % 2, "<b>A & B</b>", None))
        obs.loc[obs.index[0], "age"] = np.nan
        fig = plots.plot_interactive(self.x, obs, "age", hover=["note"])
        self.assertEqual([f.name for f in fig.data], ["age", "missing"])
        self.assertEqual(sum(len(f.x) for f in fig.data), len(obs))
        self.assertIn("&lt;b&gt;A &amp; B&lt;/b&gt;", fig.data[0].text[0])
        self.assertIn("note: missing", fig.data[1].text[0])
        fig = plots.plot_interactive(self.x, obs, "note")
        self.assertEqual({f.name for f in fig.data}, {"&lt;b&gt;A &amp; B&lt;/b&gt;", "missing"})

    def test_file_holds_everything_it_needs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "map.html"
            plots.plot_interactive(self.x.iloc[:, :3], self.obs, dimensions=3, method="none", path=path)
            text = path.read_text(encoding="utf-8")
        self.assertGreater(len(text), 1e6)
        self.assertNotRegex(text, r"<(script|link)[^>]*(src|href)=")
        self.assertIn(self.x.index[0], text)

    def test_unusable_input_is_explained(self):
        for message, options in (("dimensions must be", dict(dimensions=4)), ("not found in obs: nope", dict(by="nope")),
                                 ("Unknown method", dict(method="umap"))):
            with self.assertRaisesRegex(ValueError, message):
                plots.plot_interactive(self.x, self.obs, **options)
        with self.assertRaisesRegex(ValueError, "at least 3 components"):
            plots.plot_interactive(self.x.iloc[:, :2], self.obs, method="none", dimensions=3)


class Save(Case):
    def test_pages_have_the_width_of_the_journal_and_embedded_fonts(self):
        fig = plots.plot_violin(self.x, self.obs.batch, self.after)
        with tempfile.TemporaryDirectory() as folder:
            for name, (width, tallest, *_) in plots.SIZES.items():
                raw = plots.save(fig, f"{folder}/{name}.pdf", name).read_bytes()
                box = [float(v) / 72 * 25.4 for v in re.search(rb"/MediaBox \[ 0 0 ([\d.]+) ([\d.]+)", raw).groups()]
                self.assertAlmostEqual(box[0], width, places=1)
                self.assertLessEqual(box[1], tallest or 999)
                self.assertIn(b"/FontFile2", raw)
                self.assertNotIn(b"/Type3", raw)
            plots.save(fig, f"{folder}/a.svg", 100, height=50)
            head = Path(f"{folder}/a.svg").read_text()
        self.assertIn(f'width="{100 / 25.4 * 72:.2f}'[:12], head)
        self.assertNotIn("<text", head)

    def test_text_is_readable_and_the_figure_is_left_alone(self):
        from matplotlib.text import Text
        fig = plots.plot_embedding(self.x, self.obs.batch, self.after, method="pcoa")
        sizes = lambda: [t.get_fontsize() for t in fig.findobj(Text) if t.get_text()]
        fig.draw_without_rendering()
        used, plain = [], (sizes(), tuple(fig.get_size_inches()))
        write = type(fig).savefig
        try:
            type(fig).savefig = lambda f, *a, **k: used.extend(sizes()) or write(f, *a, **k)
            with tempfile.TemporaryDirectory() as folder:
                plots.save(fig, f"{folder}/a.pdf", "nature-double")
        finally:
            type(fig).savefig = write
        self.assertGreaterEqual(min(used), 5)
        self.assertLessEqual(max(used), 7)
        fig.draw_without_rendering()  # Ticks follow the size only when the figure is drawn.
        self.assertEqual((sizes(), tuple(fig.get_size_inches())), plain)

    def test_images_have_no_transparency_and_state_their_resolution(self):
        from PIL import Image
        fig = plots.plot_violin(self.x, self.obs.batch)
        with tempfile.TemporaryDirectory() as folder:
            for end in ("png", "tiff", "tif"):
                with Image.open(plots.save(fig, f"{folder}/a.{end}", "nature-single", dpi=300)) as image:
                    self.assertEqual(image.mode, "RGB")
                    self.assertAlmostEqual(image.width, 89 / 25.4 * 300, delta=1)
                    self.assertAlmostEqual(float(image.info["dpi"][0]), 300, delta=0.1)
                    if end != "png":
                        self.assertEqual(image.info["compression"], "tiff_lzw")

    def test_crowded_figures_and_wrong_input_are_reported(self):
        names = pd.Series([f"Batch {i % 6}" for i in range(len(self.x))], index=self.x.index)
        fig = plots.plot_violin(self.x, names, self.after)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertWarnsRegex(UserWarning, "At 60 mm, labels cover each other"):
                plots.save(fig, f"{folder}/a.pdf", 60)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                plots.save(fig, f"{folder}/a.pdf", "nature-double")
            with self.assertWarnsRegex(UserWarning, "more than the 170 mm"):
                plots.save(fig, f"{folder}/a.pdf", "nature-double", height=200)
            for message, args in (("Unknown size", ("a.pdf", "lancet")), ("must end in", ("a.eps", 89)),
                                  ("between 20 and 1000", ("a.pdf", 5))):
                with self.assertRaisesRegex(ValueError, message):
                    plots.save(fig, f"{folder}/{args[0]}", args[1])
        with self.assertRaisesRegex(TypeError, "matplotlib figure"):
            plots.save("figure", "a.pdf", 89)


class Report(Case):
    def test_report_shows_spread_and_group_differences(self):
        with tempfile.TemporaryDirectory() as folder:
            db.report(self.x.iloc[:, :30], self.obs, Path(folder) / "r.html", protected=["group", "age"], permutations=19)
            text = (Path(folder) / "r.html").read_text(encoding="utf-8")
        self.assertIn("<h2>Level and spread of each batch</h2>", text)
        self.assertIn("<h2>Group differences: group</h2>", text)
        self.assertNotIn("Group differences: age", text)
        self.assertNotIn("skipped", text)


if __name__ == "__main__":
    unittest.main()
