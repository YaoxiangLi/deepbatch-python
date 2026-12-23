"""Static publication figures. Every function returns a matplotlib Figure."""
import numpy as np
import pandas as pd

from .detection import pca_scores
from .model import _flags, _marked, _matrix, fit_batch

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "^", "s", "D", "v", "P", "X", "*"]
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DIVERGING = ["#1b64be", "#84b9f3", "#efefef", "#f29b9b", "#c42f30"]


def _plt():
    try:
        import matplotlib
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ImportError("Plots need matplotlib: pip install 'deepbatch[plot]'.") from exc
    return matplotlib, Figure


def _figure(width, height, ncols=1, nrows=1, **kw):
    _, Figure = _plt()
    fig = Figure(figsize=(width, height), layout="constrained", facecolor="white")
    axes = fig.subplots(nrows, ncols, squeeze=False, **kw)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(AXIS)
        ax.tick_params(colors=SOFT, labelsize=8, length=0)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    return fig, axes


def _title(ax, text, x="", y=""):
    ax.set_title(text, loc="left", fontsize=10, color=INK, fontweight="bold")
    ax.set_xlabel(x, fontsize=8.5, color=SOFT)
    ax.set_ylabel(y, fontsize=8.5, color=SOFT)


def _levels(labels):
    return list(pd.unique(labels))


def _legend(fig, ax, title):
    handles, names = ax.get_legend_handles_labels()
    if len(names) > 1:
        leg = fig.legend(handles, names, title=title, loc="outside right upper", frameon=False, fontsize=8,
                         title_fontsize=8, labelcolor=SOFT)
        leg.get_title().set_color(SOFT)


def _scatter(ax, xy, labels, levels):
    for i, level in enumerate(levels):
        pts = xy[np.asarray(labels == level)]
        many = len(levels) > len(COLORS)
        ax.scatter(pts[:, 0], pts[:, 1], s=30, color="#9c9c9c" if many else COLORS[i],
                   marker="o" if many else MARKERS[i], edgecolor="white", linewidth=0.6,
                   label=None if many else str(level))
        if many:  # Too many batches for distinct colours: name each centre instead.
            ax.annotate(str(level), pts.mean(0), fontsize=7, color=INK, ha="center")


def _ellipse(ax, pts, color):
    """Outline expected to hold 95% of a group if it is bivariate normal."""
    if len(pts) < 4:
        return
    value, axis = np.linalg.eigh(np.cov(pts.T))
    turn = np.linspace(0, 2 * np.pi, 100)
    ring = np.column_stack((np.cos(turn), np.sin(turn))) * np.sqrt(5.991 * np.maximum(value, 0))
    ax.plot(*(pts.mean(0) + ring @ axis.T).T, color=color, linewidth=1.2, alpha=0.8)


def plot_pca(before, labels, after=None, *, title="batch", ellipse=False):
    """PCA coloured by a label, optionally beside the corrected data and with 95% group ellipses."""
    sets = [("Before correction", before)] + ([("After correction", after)] if after is not None else [])
    levels = _levels(labels)
    fig, axes = _figure(4.3 * len(sets) + 1, 3.7, ncols=len(sets))
    for ax, (name, data) in zip(axes.flat, sets):
        scores, share = pca_scores(data, 2)
        if scores.shape[1] < 2:
            raise ValueError("PCA plots need at least two components.")
        _scatter(ax, scores.to_numpy(), labels.loc[data.index], levels)
        if ellipse and len(levels) <= len(COLORS):
            for i, level in enumerate(levels):
                _ellipse(ax, scores.to_numpy()[np.asarray(labels.loc[data.index] == level)], COLORS[i])
        _title(ax, name if after is not None else "PCA", f"PC1 ({share.iloc[0]:.0%})", f"PC2 ({share.iloc[1]:.0%})")
    _legend(fig, axes.flat[0], title)
    return fig


def plot_variance(before, obs, batch, protected=(), after=None):
    """Share of variation in the leading PCs that batch and covariates explain."""
    terms = [batch, *protected]
    fig, axes = _figure(8.6 if after is not None else 4.6, 0.55 * len(terms) + 1.5,
                        ncols=2 if after is not None else 1, sharex=True)
    for ax, name, data in zip(axes.flat, ("Before correction", "After correction"), (before, after)):
        total = ((data - data.mean()) ** 2).to_numpy().sum()
        shares = []
        for term in terms:
            z = pd.get_dummies(obs[[term]].loc[data.index], dtype=float).to_numpy()
            z = z - z.mean(0)
            u, s, _ = np.linalg.svd(z, full_matrices=False)
            u = u[:, s > 1e-9 * max(s[0], 1e-12)]
            shares.append(((u.T @ (data - data.mean()).to_numpy()) ** 2).sum() / total)
        ax.barh(range(len(terms)), shares, height=0.45, color=COLORS[0])
        for i, v in enumerate(shares):
            ax.text(v, i, f" {v:.1%}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(terms)), terms)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.18)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        _title(ax, name, "Variation explained, one factor at a time")
    return fig


def plot_rle(before, labels, after=None, *, max_samples=120):
    """Relative log expression: each sample's deviation from the feature medians."""
    sets = [("Before correction", before)] + ([("After correction", after)] if after is not None else [])
    levels = _levels(labels)
    order = np.argsort(pd.Categorical(labels.loc[before.index], categories=levels).codes, kind="stable")
    note = ""
    if len(order) > max_samples:
        order = order[np.linspace(0, len(order) - 1, max_samples).astype(int)]
        note = f" ({max_samples} of {len(before)} shown)"
    fig, axes = _figure(8.6, 2.3 * len(sets), nrows=len(sets), sharex=True, sharey=True)
    colour = pd.Categorical(labels.loc[before.index], categories=levels).codes[order]
    for ax, (name, data) in zip(axes.flat, sets):
        r = (data - data.median()).to_numpy()[order]
        q = np.percentile(r, [10, 25, 50, 75, 90], axis=1)
        for i in np.unique(colour):
            c = COLORS[i] if len(levels) <= len(COLORS) else COLORS[i % 2]
            k = np.flatnonzero(colour == i)
            ax.vlines(k, q[0, k], q[4, k], color=c, linewidth=0.8, alpha=0.5)
            ax.vlines(k, q[1, k], q[3, k], color=c, linewidth=3, alpha=0.85, label=str(levels[i]))
            ax.plot(k, q[2, k], ".", color=INK, markersize=2.5)
        ax.axhline(0, color=SOFT, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        ax.set_xticks([])
        _title(ax, name, "", "Deviation")
    axes.flat[-1].set_xlabel("Samples, grouped by batch" + note, fontsize=8.5, color=SOFT)
    if len(levels) <= len(COLORS):
        _legend(fig, axes.flat[0], "batch")
    return fig


def plot_density(before, labels, after=None):
    """Distribution of all values in each batch."""
    sets = [("Before correction", before)] + ([("After correction", after)] if after is not None else [])
    levels = _levels(labels)
    fig, axes = _figure(4.3 * len(sets) + 1, 3.2, ncols=len(sets), sharey=True)
    for ax, (name, data) in zip(axes.flat, sets):
        x = data.to_numpy()
        lo, hi = np.percentile(x, [0.2, 99.8])
        edges = np.linspace(lo, hi, 61)
        for i, level in enumerate(levels):
            h, _ = np.histogram(x[np.asarray(labels.loc[data.index] == level)], edges, density=True)
            h = np.convolve(np.pad(h, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid")
            ax.plot((edges[1:] + edges[:-1]) / 2, h, linewidth=1.8, label=str(level),
                    color=COLORS[i] if len(levels) <= len(COLORS) else "#9c9c9c")
        _title(ax, name, "Value", "Density")
    axes.flat[0].set_ylim(0, max(line.get_ydata().max() for ax in axes.flat for line in ax.lines) * 1.06)
    if len(levels) <= len(COLORS):
        _legend(fig, axes.flat[0], "batch")
    return fig


def _heat(fig, ax, values, colors, vmin, vmax, label, bar=True):
    from matplotlib.colors import LinearSegmentedColormap
    im = ax.imshow(values, cmap=LinearSegmentedColormap.from_list("deepbatch", colors), vmin=vmin, vmax=vmax,
                   aspect="auto", interpolation="nearest")
    ax.grid(False)
    if not bar:
        return
    bar = fig.colorbar(im, ax=ax, shrink=0.8)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=SOFT, labelsize=8, length=0)
    bar.set_label(label, fontsize=8, color=SOFT)


def plot_confounding(obs, batch, covariate):
    """Number of samples in every batch-by-group cell; empty cells signal confounding."""
    table = pd.crosstab(obs[batch], obs[covariate])
    fig, axes = _figure(max(3.6, 0.8 * table.shape[1] + 2.6), max(2.2, 0.38 * len(table) + 1.4))
    ax = axes[0, 0]
    top = table.to_numpy().max()
    _heat(fig, ax, table, BLUES, 0, top, "Samples")
    for (i, j), v in np.ndenumerate(table.to_numpy()):
        ax.text(j, i, v, ha="center", va="center", fontsize=8.5, color="white" if v > 0.55 * top else INK)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(len(table)), table.index)
    _title(ax, "Samples per batch and group", covariate, batch)
    return fig


def plot_correlation(before, labels, after=None, *, max_samples=200):
    """Sample-to-sample correlation, ordered by batch."""
    sets = [("Before correction", before)] + ([("After correction", after)] if after is not None else [])
    codes = pd.Categorical(labels.loc[before.index], categories=_levels(labels)).codes
    order = np.argsort(codes, kind="stable")
    if len(order) > max_samples:
        order = order[np.linspace(0, len(order) - 1, max_samples).astype(int)]
    mats = [np.corrcoef((d - d.mean()).to_numpy()[order]) for _, d in sets]
    top = max(np.nanpercentile(np.abs(m[~np.eye(len(m), dtype=bool)]), 99) for m in mats)
    fig, axes = _figure(4.2 * len(sets), 3.4, ncols=len(sets))
    cuts = np.flatnonzero(np.diff(codes[order])) + 0.5
    for ax, (name, _), m in zip(axes.flat, sets, mats):
        _heat(fig, ax, m, DIVERGING, -top, top, "Correlation of centred samples")
        for c in cuts:
            ax.axhline(c, color="white", linewidth=1.2)
            ax.axvline(c, color="white", linewidth=1.2)
        ax.set_xticks([])
        ax.set_yticks([])
        _title(ax, name, "Samples, grouped by batch")
    return fig


def plot_pvalues(features):
    """Histogram of per-feature batch p-values; a flat line means no batch effect."""
    p = np.asarray(features["p_value"], float)
    p = p[np.isfinite(p)]
    fig, axes = _figure(4.6, 3)
    ax = axes[0, 0]
    ax.hist(p, bins=np.linspace(0, 1, 21), color=COLORS[0], edgecolor="white", linewidth=1.2)
    ax.axhline(len(p) / 20, color=SOFT, linewidth=1.5, linestyle=(0, (4, 2.7)))
    ax.text(1, len(p) / 20, f"No batch effect: {len(p) / 20:.0f}", ha="right", va="bottom", fontsize=8, color=SOFT)
    _title(ax, "Per-feature batch tests", "p-value", "Features")
    return fig


def plot_volcano(data, obs, batch, protected=(), *, target=None, baseline=None, label=5):
    """Batch difference and evidence for every feature, between two batches."""
    from .detection import bh
    from scipy.stats import t
    cov = obs[list(protected)] if protected else None
    fit = fit_batch(data, obs[batch], cov)
    levels = fit.offsets.index
    baseline = levels[0] if baseline is None else baseline
    target = levels[-1] if target is None else target
    c = fit.batch_contrast(target, baseline)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 2 * t.sf(np.abs(c.estimate / c.standard_error), fit.residual_df)
    y = -np.log10(np.maximum(p, 1e-300))
    hit = np.nan_to_num(bh(p), nan=1) < 0.05
    fig, axes = _figure(5.2, 3.7)
    ax = axes[0, 0]
    ax.scatter(c.estimate[~hit], y[~hit], s=14, color=AXIS, linewidth=0, label="Not significant")
    ax.scatter(c.estimate[hit], y[hit], s=18, color=COLORS[0], edgecolor="white", linewidth=0.4,
               label="BH q < 0.05")
    for i in np.argsort(-np.nan_to_num(y))[:label]:
        if hit[i]:
            ax.annotate(str(data.columns[i])[:22], (c.estimate.iloc[i], y[i]), xytext=(4, 2),
                        textcoords="offset points", fontsize=7, color=INK)
    ax.axvline(0, color=AXIS, linewidth=0.8)
    _title(ax, f"Batch {target} minus batch {baseline}", "Adjusted difference", "-log10 p")
    _legend(fig, ax, "")
    return fig


def plot_run_order(data, obs, feature, *, order="order", batch="batch", reference="reference"):
    """One feature against run order, with shared reference or QC samples highlighted."""
    fig, axes = _figure(8.6, 2.8)
    ax = axes[0, 0]
    seq = obs.sort_values([batch, order]).index if obs.groupby(batch)[order].min().nunique() == 1 else (
        obs.sort_values(order).index)
    y, meta = data.loc[seq, feature].to_numpy(), obs.loc[seq]
    pos = np.arange(len(seq))
    ref = _marked(meta, reference)
    ref = np.zeros(len(seq), bool) if ref is None else ref.to_numpy()
    ax.scatter(pos[~ref], y[~ref], s=14, color=AXIS, linewidth=0, label="Study samples")
    if ref.any():
        ax.scatter(pos[ref], y[ref], s=30, color=COLORS[1], marker="D", edgecolor="white", linewidth=0.6,
                   label="Reference / QC")
    b = meta[batch].to_numpy()
    starts = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    for s in starts:
        if s:
            ax.axvline(s - 0.5, color=AXIS, linewidth=0.8)
        ax.text(s, 1.0, f" {b[s]}", transform=ax.get_xaxis_transform(), fontsize=8, color=SOFT, va="top")
    ax.grid(axis="x", visible=False)
    _title(ax, str(feature), "Run order", "Value")
    _legend(fig, ax, "")
    return fig


def plot_scorecard(table):
    """Held-out batch signal left (lower is better) and biology kept (higher is better)."""
    t = table.dropna(subset=["batch_left"]).sort_values("rank")
    panels = [("batch_left", "Batch signal left (lower is better)")]
    if t.biology_kept.notna().any():
        panels.append(("biology_kept", "Biology kept (higher is better)"))
    fig, axes = _figure(4.4 * len(panels), 0.34 * len(t) + 1.4, ncols=len(panels), sharey=True)
    for ax, (column, title) in zip(axes.flat, panels):
        v = t[column].to_numpy()
        ax.hlines(range(len(t)), 0, v, color=GRID, linewidth=2)
        ax.plot(v, range(len(t)), "o", color=COLORS[0], markersize=8, markeredgecolor="white")
        for i, value in enumerate(v):
            ax.annotate(f"{value:.3f}", (value, i), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
        ax.axvline(0, color=AXIS, linewidth=0.8)
        ax.margins(x=0.2, y=0.12)
        ax.grid(axis="y", visible=False)
        _title(ax, title, "Adjusted share of held-out variation")
    axes[0, 0].set_yticks(range(len(t)), t.index)
    axes[0, 0].invert_yaxis()
    return fig


def _sets(before, after):
    return [("Before correction", before)] + ([("After correction", after)] if after is not None else [])


def _caption(fig, text):
    fig.supxlabel(text, fontsize=7.5, color=SOFT, x=0.01, ha="left", wrap=True)


def _pick(data, obs, batch, protected, count):
    """Features most affected by batch, strongest first."""
    from .evaluation import feature_batch_tests
    protected = [protected] if isinstance(protected, str) else list(protected)
    r2 = feature_batch_tests(data, obs[batch], obs[protected] if protected else None).partial_r2
    return list(r2.sort_values(ascending=False, kind="stable").dropna().index[:count])


def _smooth(t, y, new):
    """Local-linear curve through (t, y), held flat outside the range of t; None with under four times."""
    grid = np.unique(t)
    if len(grid) < 4:
        return None
    mean = np.array([y[t == g].mean() for g in grid])
    k = max(4, len(grid) // 2 + 1)
    fit = np.empty(len(grid))
    for i, g in enumerate(grid):
        d = np.abs(grid - g)
        w = np.maximum(0, 1 - (d / np.sort(d)[k - 1]) ** 3) ** 3
        x = np.column_stack((np.ones(len(grid)), grid - g))
        fit[i] = np.linalg.lstsq(x * np.sqrt(w)[:, None], mean * np.sqrt(w), rcond=None)[0][0]
    return np.interp(new, grid, fit)


def _sequence(obs, batch, order):
    """Sample positions along the run; an order that restarts in every batch is chained."""
    if order not in obs or not pd.api.types.is_numeric_dtype(obs[order]) or obs[order].isna().any():
        raise ValueError(f"Supply a complete numeric run-order column named '{order}'.")
    if obs[order].duplicated().any():
        return obs.assign(_b=pd.factorize(obs[batch])[0]).sort_values(["_b", order], kind="stable").index
    return obs.sort_values(order).index


def _batches(ax, labels):
    """Mark where each batch starts along a run."""
    labels = np.asarray(labels)
    for s in np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]]):
        if s:
            ax.axvline(s - 0.5, color=AXIS, linewidth=0.8)
        ax.text(s, 1.0, f" {labels[s]}", transform=ax.get_xaxis_transform(), fontsize=8, color=SOFT, va="top")


def _reference(obs, reference, least):
    if reference not in obs:
        raise ValueError(f"This plot needs a Boolean '{reference}' column marking shared reference samples.")
    ref = _flags(obs, reference).to_numpy()
    if ref.sum() < least:
        raise ValueError(f"This plot needs at least {least} reference samples.")
    return ref


def _pcoa(far):
    """Principal coordinates of a distance matrix, and the share of the total that each axis shows."""
    d = far ** 2
    value, vector = np.linalg.eigh(-0.5 * (d - d.mean(0) - d.mean(1, keepdims=True) + d.mean()))
    top = vector[:, [-1, -2]] * np.sqrt(np.maximum(value[[-1, -2]], 0))
    top *= np.sign(top[np.abs(top).argmax(0), [0, 1]])
    return top, value[[-1, -2]] / value[value > 0].sum()


def plot_embedding(before, labels, after=None, *, method="umap", title="batch", seed=0, distance="euclidean"):
    """Two-dimensional map of the samples or cells.

    method: 'umap', 'tsne', 'pcoa' (principal coordinates), 'nmds' (nonmetric
    scaling, with its stress in the title), 'bray' (short for 'pcoa' with
    Bray-Curtis distances) or 'none' to draw the first two columns of an
    embedding you already have, such as the output of `integrate`.
    distance: for 'pcoa' and 'nmds', 'euclidean' or, for nonnegative
    abundances, 'bray' (Bray-Curtis).
    """
    if distance not in ("euclidean", "bray"):
        raise ValueError("distance must be 'euclidean' or 'bray'.")
    stress = []

    def place(data):
        x = _matrix(data)
        if method == "none":
            return x[:, :2], None
        if len(x) < 5:
            raise ValueError("Maps need at least five samples.")
        if method in ("pcoa", "bray", "nmds"):
            from scipy.spatial.distance import cdist
            bray = "bray" in (method, distance)
            if bray and ((x < 0).any() or (x.sum(1) <= 0).any()):
                raise ValueError("Bray-Curtis distances need nonnegative abundances and no empty samples.")
            if method == "nmds" and len(x) > 2000:
                raise ValueError("NMDS compares all pairs of samples and is too slow above 2000 of them. Use 'umap' or "
                                 "'pcoa', or map a subset.")
            far = cdist(x, x, "braycurtis" if bray else "euclidean")
            top, share = _pcoa(far)
            if method != "nmds":
                return top, share
            top, s = _nmds(far, top)
            stress.append(s)
            return top, None
        z = pca_scores(data, 30)[0].to_numpy() if x.shape[1] > 30 else x
        if method == "umap":
            try:
                from umap import UMAP
            except ImportError as exc:
                raise ImportError("UMAP needs umap-learn: pip install 'deepbatch[maps]'.") from exc
            return UMAP(n_neighbors=min(15, len(z) - 1), random_state=seed, n_jobs=1).fit_transform(z), None
        try:
            from sklearn.manifold import TSNE
        except ImportError as exc:
            raise ImportError("t-SNE needs scikit-learn: pip install 'deepbatch[maps]'.") from exc
        return TSNE(perplexity=min(30, (len(z) - 1) / 3), init="pca", random_state=seed).fit_transform(z), None

    names = dict(umap="UMAP", tsne="t-SNE", pcoa="PCoA", nmds="NMDS", bray="PCoA", none="Component")
    if method not in names:
        raise ValueError(f"Unknown method '{method}'. Choose from: {', '.join(names)}.")
    sets, levels = _sets(before, after), _levels(labels)
    if method == "nmds":  # Its title and note need the room that long names would take.
        labels = labels.map(dict(zip(levels, _short(levels))))
        levels = _levels(labels)
    fig, axes = _figure(4.3 * len(sets) + 1, 3.8, ncols=len(sets))
    for ax, (name, data) in zip(axes.flat, sets):
        xy, share = place(data)
        lab = np.asarray(labels.loc[data.index])
        if len(xy) <= 500:
            _scatter(ax, xy, labels.loc[data.index], levels)
        else:  # Draw cells in random order so that no batch covers another.
            code = pd.Categorical(lab, categories=levels).codes
            mix = np.random.default_rng(seed).permutation(len(xy))
            size = max(1.5, min(12, 9000 / len(xy)))
            many = len(levels) > len(COLORS)
            ax.scatter(*xy[mix].T, s=size, linewidth=0, alpha=0.8, rasterized=True,
                       c="#9c9c9c" if many else np.array(COLORS)[code[mix]])
            for i, level in enumerate([] if many else levels):
                ax.scatter([], [], s=30, color=COLORS[i], label=str(level))
        axis = [f"{names[method]} {i + 1}" + (f" ({share[i]:.0%})" if share is not None else "") for i in (0, 1)]
        name = name if after is not None else names[method]
        _title(ax, f"{name} (stress {stress[-1]:.2f})" if method == "nmds" else name, *axis)
        if share is None and method != "none":
            ax.set_xticks([])
            ax.set_yticks([])
    if method in ("umap", "tsne"):
        _caption(fig, "Read which points sit together; distances between separate groups carry little meaning.")
    if method == "nmds":
        _caption(fig, _stress_note(stress))
    _legend(fig, axes.flat[0], title)
    return fig


def plot_scree(before, after=None, *, components=15):
    """Share of variation in each principal component."""
    sets = _sets(before, after)
    fig, axes = _figure(4.3 * len(sets), 2.9, ncols=len(sets), sharey=True)
    for ax, (name, data) in zip(axes.flat, sets):
        share = pca_scores(data, components)[1].to_numpy()
        k = np.arange(1, len(share) + 1)
        ax.bar(k, share, width=0.65, color=COLORS[0])
        ax.text(1, share[0], f"{share[0]:.0%}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(k[::2])
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.12)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        _title(ax, name if after is not None else "Principal components", "Component", "Share of variation")
    return fig


def plot_heatmap(before, obs, batch, protected=(), after=None, *, features=40, max_samples=200):
    """Features most affected by batch, with samples grouped by batch and clustered within it.

    Values are centred per feature and divided by the feature's standard
    deviation before correction, so both panels share one scale.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    protected = [protected] if isinstance(protected, str) else list(protected)
    top = _pick(before, obs, batch, protected, features)
    x = before[top]
    sd = x.std().replace(0, 1)
    z = ((x - x.mean()) / sd).to_numpy()
    rows = leaves_list(linkage(z.T, "average")) if len(top) > 2 else np.arange(len(top))
    b = obs.loc[before.index, batch]
    columns = []
    for level in _levels(b):
        i = np.flatnonzero(b == level)
        columns.append(i[leaves_list(linkage(z[i], "average"))] if len(i) > 2 else i)
    columns = np.concatenate(columns)
    note = ""
    if len(columns) > max_samples:
        columns = columns[np.linspace(0, len(columns) - 1, max_samples).astype(int)]
        note = f" ({max_samples} of {len(before)} shown)"
    sets = _sets(before, after)
    group = obs.loc[before.index, protected[0]] if protected and obs[protected[0]].nunique() <= len(COLORS) else None
    height = 0.14 * len(top) + 1.6
    fig, axes = _figure(4.8 * len(sets) + 1, height, ncols=len(sets), nrows=1 + (group is not None),
                        height_ratios=[0.16, height - 1] if group is not None else None)
    lab = b.to_numpy()[columns]
    starts = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]])
    for j, (name, data) in enumerate(sets):
        ax = axes[-1, j]
        y = ((data[top] - data[top].mean()) / sd).to_numpy()[columns][:, rows].T
        _heat(fig, ax, y, DIVERGING, -2.5, 2.5, "SD from feature mean", bar=j == len(sets) - 1)
        for s in starts[1:]:
            ax.axvline(s - 0.5, color="white", linewidth=2)
        ax.set_xticks([(a + e - 1) / 2 for a, e in zip(starts, np.r_[starts[1:], len(lab)])],
                      [str(lab[s]) for s in starts])
        if len(top) <= 60 and j == 0:
            ax.set_yticks(range(len(top)), [str(top[i])[:24] for i in rows], fontsize=6)
        else:
            ax.set_yticks([])
        _title(ax, "" if group is not None else name, f"Samples by {batch}{note}")
        if group is not None:
            from matplotlib.colors import ListedColormap
            strip, levels = axes[0, j], _levels(group)
            code = pd.Categorical(group, categories=levels).codes[columns]
            strip.imshow(code[None], cmap=ListedColormap(COLORS[:len(levels)]), vmin=-0.5, vmax=len(levels) - 0.5,
                         aspect="auto", interpolation="nearest")
            for s in starts[1:]:
                strip.axvline(s - 0.5, color="white", linewidth=2)
            strip.grid(False)
            strip.set_xticks([])
            strip.set_yticks([])
            strip.spines[:].set_visible(False)
            _title(strip, name)
            if j == 0:
                for i, level in enumerate(levels):
                    strip.plot([], [], "s", color=COLORS[i], label=str(level))
    if group is not None:
        _legend(fig, axes[0, 0], protected[0])
    return fig


def plot_dendrogram(before, labels, after=None, *, title="batch", max_samples=300):
    """Average-linkage tree of the samples on correlation distance, with labels under the leaves."""
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    if not 3 <= len(before) <= max_samples:
        raise ValueError(f"A readable tree needs 3 to {max_samples} samples; subset the data first.")
    sets, levels = _sets(before, after), _levels(labels)
    fig, axes = _figure(9.2, 2.6 * len(sets), nrows=len(sets))
    for ax, (name, data) in zip(axes.flat, sets):
        d = 1 - np.corrcoef(_matrix(data) - _matrix(data).mean(0))
        np.fill_diagonal(d, 0)
        tree = dendrogram(linkage(squareform(np.maximum(d, 0), checks=False), "average"), no_plot=True)
        for x, y in zip(tree["icoord"], tree["dcoord"]):
            ax.plot(x, y, color="#9c9c9c", linewidth=0.8)
        lab = labels.loc[data.index].to_numpy()[tree["leaves"]]
        base = -0.05 * max(max(y) for y in tree["dcoord"])
        size = min(28, 5000 / len(lab))
        for i, level in enumerate(levels):
            k = np.flatnonzero(lab == level)
            many = len(levels) > len(COLORS)
            ax.scatter(10 * k + 5, np.full(len(k), base), s=size, linewidth=0, clip_on=False,
                       marker="o" if many else MARKERS[i], color="#9c9c9c" if many else COLORS[i],
                       label=None if many else str(level))
        ax.grid(axis="x", visible=False)
        ax.set_xticks([])
        ax.margins(x=0.01)
        _title(ax, name if after is not None else "Sample clustering", "", "1 - correlation")
    _legend(fig, axes.flat[0], title)
    return fig


def plot_missing(data, obs, batch, *, features=60):
    """Missing values: share in each sample, and the features whose missingness differs most by batch.

    Zeros count as measured values; replace them first if zero means missing.
    """
    absent = np.isnan(_matrix(data, allow_missing=True))
    if not absent.any():
        raise ValueError("There are no missing values. If zero means missing, replace zeros first.")
    b = obs.loc[data.index, batch]
    levels = _levels(b)
    rate = np.stack([absent[np.asarray(b == v)].mean(0) for v in levels])
    gap = rate.max(0) - rate.min(0)
    top = np.argsort(-gap, kind="stable")[:min(features, (gap > 0).sum())]
    top = top[np.argsort(-rate[:, top].mean(0), kind="stable")]
    fig, axes = _figure(9.6, max(2.8, 0.32 * len(levels) + 1.7), ncols=2, width_ratios=[1, 1.5])
    left, right = axes[0]
    r = np.random.default_rng(0)
    for i, v in enumerate(levels):
        y = absent[np.asarray(b == v)].mean(1)
        left.scatter(y, i + r.uniform(-0.18, 0.18, len(y)), s=16, color=COLORS[0], alpha=0.6, linewidth=0)
        left.plot([np.median(y)] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=2)
    left.set_yticks(range(len(levels)), levels)
    left.set_ylim(len(levels) - 0.5, -0.5)
    left.set_xlim(left=min(0, left.get_xlim()[0]))
    left.grid(axis="y", visible=False)
    left.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _title(left, "Missing in each sample", "Features missing (line: median)", batch)
    if len(top):
        _heat(fig, right, rate[:, top], BLUES, 0, 1, "Share of samples missing")
        right.set_yticks(range(len(levels)), levels)
        right.set_xticks([])
        _title(right, "Features that differ most between batches", f"{len(top)} of {data.shape[1]} features")
    else:
        right.set_visible(False)
    return fig


def _binned(x, y, bins):
    """Median of y in equally filled bins of x."""
    order = np.argsort(x, kind="stable")
    parts = [p for p in np.array_split(order, min(bins, max(1, len(x) // 5))) if len(p)]
    return np.array([np.median(x[p]) for p in parts]), np.array([np.median(y[p]) for p in parts])


def plot_mean_variance(before, labels, after=None, *, bins=20):
    """Typical standard deviation at each level of the mean, for every batch."""
    sets, levels = _sets(before, after), _levels(labels)
    fig, axes = _figure(4.3 * len(sets) + 1, 3.2, ncols=len(sets), sharey=True)
    for ax, (name, data) in zip(axes.flat, sets):
        for i, level in enumerate(levels):
            part = data[np.asarray(labels.loc[data.index] == level)].to_numpy()
            if len(part) < 3:
                continue
            many = len(levels) > len(COLORS)
            ax.plot(*_binned(part.mean(0), part.std(0, ddof=1), bins), linewidth=1.8, markersize=4,
                    marker=None if many else MARKERS[i], color="#9c9c9c" if many else COLORS[i],
                    label=None if many else str(level))
        ax.set_ylim(bottom=0)
        _title(ax, name if after is not None else "Mean and spread", "Feature mean",
               "Standard deviation (median)")
    _legend(fig, axes.flat[0], "batch")
    return fig


def plot_ma(data, labels, *, max_batches=9):
    """Each batch against all other samples: difference against mean level, one dot per feature."""
    levels = _levels(labels)
    if len(levels) > max_batches:
        raise ValueError(f"Showing {len(levels)} batches would be unreadable; subset to at most {max_batches}.")
    if len(levels) < 2:
        raise ValueError("At least two batches are required.")
    ncols = min(3, len(levels))
    nrows = -(-len(levels) // ncols)
    fig, axes = _figure(3.1 * ncols, 2.7 * nrows, ncols=ncols, nrows=nrows, sharex=True, sharey=True)
    x = data.to_numpy()
    lab = np.asarray(labels.loc[data.index])
    for ax, level in zip(axes.flat, levels):
        a, b = x[lab == level].mean(0), x[lab != level].mean(0)
        ax.scatter((a + b) / 2, a - b, s=8, color=AXIS, linewidth=0, rasterized=len(a) > 5000)
        ax.axhline(0, color=SOFT, linewidth=0.8)
        ax.plot(*_binned((a + b) / 2, a - b, 15), color=COLORS[0], linewidth=2)
        _title(ax, str(level), "Mean level", "Batch minus the rest")
    for k, ax in enumerate(axes.flat):
        ax.set_visible(k < len(levels))
        ax.tick_params(labelbottom=k + ncols >= len(levels))
    _caption(fig, "Blue line: median difference. A flat line away from zero is a shift; a slope depends on the level.")
    return fig


def plot_qq(features):
    """Observed against expected per-feature batch p-values, with a 95% band for no batch effect."""
    from scipy.stats import beta
    p = np.asarray(features["p_value"], float)
    p = np.sort(np.maximum(p[np.isfinite(p)], 1e-300))
    if not len(p):
        raise ValueError("There are no finite p-values.")
    n, i = len(p), np.arange(1, len(p) + 1)
    x = -np.log10((i - 0.5) / n)
    fig, axes = _figure(4, 3.6)
    ax = axes[0, 0]
    ax.fill_between(x, -np.log10(beta.ppf(0.975, i, n - i + 1)), -np.log10(beta.ppf(0.025, i, n - i + 1)),
                    color=GRID, linewidth=0, label="Expected without batch effect")
    ax.plot(x, x, color=SOFT, linewidth=1)
    ax.scatter(x, -np.log10(p), s=12, color=COLORS[0], linewidth=0, label="Features", rasterized=n > 5000)
    ax.legend(frameon=False, fontsize=8, labelcolor=SOFT, loc="upper left")
    _title(ax, "Per-feature batch tests", "Expected -log10 p", "Observed -log10 p")
    return fig


def plot_forest(data, obs, batch, protected=(), *, target=None, baseline=None, features=15):
    """Adjusted difference between two batches with 95% intervals, for the most affected features."""
    protected = [protected] if isinstance(protected, str) else list(protected)
    fit = fit_batch(data, obs[batch], obs[protected] if protected else None)
    levels = fit.offsets.index
    baseline = levels[0] if baseline is None else baseline
    target = levels[-1] if target is None else target
    c = fit.batch_contrast(target, baseline)
    with np.errstate(divide="ignore", invalid="ignore"):
        strength = np.abs(c.estimate / c.standard_error)
    c = c.loc[strength.sort_values(ascending=False, kind="stable").dropna().index[:features]].sort_values("estimate")
    lo, hi = [c[k] for k in c.columns if "low" in k or "high" in k or "upper" in k]
    fig, axes = _figure(5.6, 0.25 * len(c) + 1.2)
    ax = axes[0, 0]
    y = range(len(c))
    ax.hlines(y, lo, hi, color=COLORS[0], linewidth=2)
    ax.plot(c.estimate, y, "o", color=COLORS[0], markersize=7, markeredgecolor="white")
    ax.axvline(0, color=SOFT, linewidth=0.8)
    ax.set_yticks(y, [str(v)[:28] for v in c.index])
    ax.grid(axis="y", visible=False)
    _title(ax, f"Batch {target} minus batch {baseline}", "Adjusted difference with 95% interval")
    return fig


def plot_features(before, obs, batch, features=None, *, after=None, by=None, protected=(), count=4):
    """Values of single features in every batch; by default those most affected by batch.

    by: optional column for colour, such as the biological group.
    """
    features = _pick(before, obs, batch, protected, count) if features is None else (
        [features] if isinstance(features, str) else list(features))
    unknown = [f for f in features if f not in before.columns]
    if unknown:
        raise ValueError(f"Unknown features: {', '.join(map(str, unknown[:5]))}.")
    sets = _sets(before, after)
    b = obs.loc[before.index, batch]
    levels = _levels(b)
    group = obs.loc[before.index, by] if by else pd.Series("", index=before.index)
    groups = _levels(group)
    if len(groups) > len(COLORS):
        raise ValueError(f"'{by}' has too many levels to colour.")
    fig, axes = _figure(2.5 * len(features) + 1, 2.5 * len(sets), ncols=len(features), nrows=len(sets),
                        sharex=True, sharey="col")
    r = np.random.default_rng(0)
    for j, f in enumerate(features):
        for i, (name, data) in enumerate(sets):
            ax = axes[i, j]
            for g, value in enumerate(groups):
                k = np.asarray(group == value)
                at = pd.Categorical(b[k], categories=levels).codes
                ax.scatter(at + r.uniform(-0.2, 0.2, k.sum()), data[f].to_numpy()[k], s=14, color=COLORS[g],
                           marker=MARKERS[g], alpha=0.75, linewidth=0, label=str(value) if by else None)
            for x, level in enumerate(levels):
                m = np.median(data[f].to_numpy()[np.asarray(b == level)])
                ax.plot([x - 0.32, x + 0.32], [m, m], color=INK, linewidth=2)
            ax.set_xticks(range(len(levels)), levels, rotation=0 if len(levels) <= 6 else 90)
            ax.grid(axis="x", visible=False)
            _title(ax, str(f)[:24] if i == 0 else "", batch if i == len(sets) - 1 else "",
                   name if j == 0 else "")
    if by:
        _legend(fig, axes[0, 0], by)
    return fig


def plot_control_chart(before, obs, feature=None, *, after=None, order="order", batch="batch", reference="reference"):
    """Shared QC samples along the run, with limits at 2 and 3 standard deviations.

    Without `feature` it follows the median of all features. The centre and the
    limits are robust (median and scaled MAD), so outliers do not hide themselves.
    """
    ref = _reference(obs.loc[before.index], reference, 5)
    if feature is not None and feature not in before.columns:
        raise ValueError(f"Unknown feature '{feature}'.")
    seq = _sequence(obs.loc[before.index][ref], batch, order)
    sets = _sets(before, after)
    fig, axes = _figure(8.6, 2.5 * len(sets), nrows=len(sets), sharex=True, sharey=True)
    pos = np.arange(len(seq))
    flagged = None
    for ax, (name, data) in zip(axes.flat, sets):
        y = (data.loc[seq].median(axis=1) if feature is None else data.loc[seq, feature]).to_numpy()
        mid = np.median(y)
        sd = 1.4826 * np.median(np.abs(y - mid))
        out = np.abs(y - mid) > 3 * sd
        ax.axhspan(mid - 2 * sd, mid + 2 * sd, color=GRID, alpha=0.6, linewidth=0, label="Within 2 SD")
        ax.axhline(mid, color=SOFT, linewidth=1)
        for k in (-3, 3):
            ax.axhline(mid + k * sd, color=SOFT, linewidth=1, linestyle=(0, (4, 2.7)), label="3 SD" if k == 3 else None)
        ax.plot(pos, y, color=AXIS, linewidth=1, zorder=1)
        ax.scatter(pos[~out], y[~out], s=28, color=COLORS[0], edgecolor="white", linewidth=0.6, zorder=3, label="QC sample")
        if out.any():
            flagged = ax.scatter(pos[out], y[out], s=42, color="#c42f30", marker="X", edgecolor="white",
                                 linewidth=0.6, zorder=3)
        _batches(ax, obs.loc[seq, batch])
        ax.grid(False)
        ax.set_xticks([])
        what = "Median of all features" if feature is None else str(feature)
        _title(ax, f"{name}: {out.sum()} of {len(y)} beyond 3 SD", "", what)
    axes.flat[-1].set_xlabel("QC samples in run order", fontsize=8.5, color=SOFT)
    if flagged is not None:
        axes.flat[0].scatter([], [], s=42, color="#c42f30", marker="X", label="Beyond 3 SD")
    _legend(fig, axes.flat[0], "")
    return fig


def plot_drift(before, obs, feature=None, *, after=None, order="order", batch="batch", reference="reference"):
    """One feature along the run, with the trend of the QC samples in every batch."""
    meta = obs.loc[before.index]
    ref = pd.Series(_reference(meta, reference, 4), index=before.index)
    seq = _sequence(meta, batch, order)
    feature = _pick(before, obs, batch, (), 1)[0] if feature is None else feature
    if feature not in before.columns:
        raise ValueError(f"Unknown feature '{feature}'.")
    sets = _sets(before, after)
    fig, axes = _figure(8.6, 2.5 * len(sets), nrows=len(sets), sharex=True, sharey=True)
    pos, q, b = np.arange(len(seq)), ref.loc[seq].to_numpy(), meta.loc[seq, batch].to_numpy()
    for ax, (name, data) in zip(axes.flat, sets):
        y = data.loc[seq, feature].to_numpy()
        ax.scatter(pos[~q], y[~q], s=12, color=AXIS, linewidth=0, label="Study samples")
        ax.scatter(pos[q], y[q], s=28, color=COLORS[1], marker="D", edgecolor="white", linewidth=0.6,
                   label="Reference / QC")
        first = True
        for level in _levels(b):
            i = np.flatnonzero(b == level)
            curve = _smooth(pos[i][q[i]], y[i][q[i]], pos[i])
            if curve is not None:
                ax.plot(pos[i], curve, color=COLORS[0], linewidth=2, label="QC trend" if first else None)
                first = False
        _batches(ax, b)
        ax.grid(axis="x", visible=False)
        _title(ax, name if after is not None else str(feature), "", str(feature)[:24])
    axes.flat[-1].set_xlabel("Run order", fontsize=8.5, color=SOFT)
    _legend(fig, axes.flat[0], "")
    return fig


def _rsd(data, log2):
    x = 2 ** data.to_numpy() if log2 else data.to_numpy()
    mean = x.mean(0)
    return 100 * np.divide(x.std(0, ddof=1), mean, out=np.full(len(mean), np.nan), where=mean > 0)


def plot_rsd(sets, obs, *, reference="reference", limits=(20, 30), log2=True):
    """Share of features whose QC samples vary less than each cut-off.

    sets: a DataFrame, or a dict of names to DataFrames, for instance several
    corrections of the same data. log2: values are log2 and are converted back.
    """
    sets = sets if isinstance(sets, dict) else {"Data": sets}
    if len(sets) > len(COLORS):
        raise ValueError(f"Compare at most {len(COLORS)} versions in one plot.")
    fig, axes = _figure(6.4, 3.5)
    ax = axes[0, 0]
    right = 1.5 * max(limits)
    for i, (name, data) in enumerate(sets.items()):
        ref = _reference(obs.loc[data.index], reference, 3)
        v = np.sort(_rsd(data[ref], log2))
        n, v = len(v), v[np.isfinite(v)]
        right = max(right, min(100, np.percentile(v, 90)))
        ax.step(np.r_[0, v], np.arange(len(v) + 1) / n, where="post", linewidth=2, color=COLORS[i],
                label=f"{name} (median {np.median(v):.1f}%)")
    for k in limits:
        ax.axvline(k, color=SOFT, linewidth=0.8, linestyle=(0, (4, 2.7)))
    ax.set_xlim(0, right)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False, fontsize=8, labelcolor=SOFT, loc="lower right")
    _title(ax, "Precision of the QC samples", "Relative standard deviation", "Features at or below")
    return fig


def plot_replicates(before, obs, sample, batch="batch", *, after=None, max_pairs=1500, seed=0):
    """Correlation between pairs: same sample in one batch, same sample across batches, different samples.

    sample: column identifying the biological sample, equal for replicates.
    """
    meta = obs.loc[before.index]
    s, b = pd.factorize(meta[sample])[0], pd.factorize(meta[batch])[0]
    i, j = np.triu_indices(len(s), 1)
    known = (s[i] >= 0) & (s[j] >= 0)
    kinds = [("Same sample,\nsame batch", known & (s[i] == s[j]) & (b[i] == b[j])),
             ("Same sample,\nother batch", known & (s[i] == s[j]) & (b[i] != b[j])),
             ("Different\nsamples", known & (s[i] != s[j]))]
    if not (kinds[0][1].any() or kinds[1][1].any()):
        raise ValueError(f"No value of '{sample}' occurs twice, so there are no replicates to compare.")
    kinds = [k for k in kinds if k[1].any()]
    sets = _sets(before, after)
    fig, axes = _figure(4.2 * len(sets), 3.3, ncols=len(sets), sharey=True)
    r = np.random.default_rng(seed)
    for ax, (name, data) in zip(axes.flat, sets):
        c = np.corrcoef(_matrix(data) - _matrix(data).mean(0))[i, j]
        for x, (_, mask) in enumerate(kinds):
            v = c[mask]
            shown = r.choice(v, max_pairs, replace=False) if len(v) > max_pairs else v
            ax.scatter(x + r.uniform(-0.25, 0.25, len(shown)), shown, s=max(3, min(16, 2500 / len(shown))),
                       color=COLORS[0], alpha=0.35, linewidth=0, rasterized=len(shown) > 500)
            m = np.median(v)
            ax.plot([x - 0.36, x + 0.36], [m, m], color=INK, linewidth=2)
            ax.annotate(f"{m:.2f}", (x + 0.36, m), xytext=(3, 0), textcoords="offset points", fontsize=8,
                        color=INK, va="center")
        ax.set_xticks(range(len(kinds)), [k[0] for k in kinds])
        ax.set_xlim(-0.5, len(kinds) - 0.3)
        ax.grid(axis="x", visible=False)
        _title(ax, name if after is not None else "Replicate agreement", "", "Correlation (line: median)")
    return fig


def plot_tradeoff(table):
    """Batch signal removed against biology kept, one point per method from `compare_methods`."""
    t = table.dropna(subset=["batch_left", "biology_kept"])
    if t.empty:
        raise ValueError("This plot needs methods with both scores; run compare_methods with protected covariates.")
    fig, axes = _figure(5.4, 3.9)
    ax = axes[0, 0]
    base = np.asarray(t.index == "none")
    ax.scatter(t.batch_left[~base], t.biology_kept[~base], s=60, color=COLORS[0], edgecolor="white", label="Method")
    ax.scatter(t.batch_left[base], t.biology_kept[base], s=60, color="#9c9c9c", marker="s", edgecolor="white",
               label="No correction")
    # Both axes start at zero, so small differences look small.
    top = [1.25 * max(t[k].max(), 0.01) for k in ("batch_left", "biology_kept")]
    low = [min(0, 1.1 * t[k].min()) for k in ("batch_left", "biology_kept")]
    ax.set_xlim(low[0] - 0.03 * top[0], top[0])
    ax.set_ylim(low[1], top[1])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}")
    points = [((x - low[0]) / (top[0] - low[0]), (y - low[1]) / (top[1] - low[1]))
              for x, y in zip(t.batch_left, t.biology_kept)]
    boxes = [(x - 0.02, y - 0.025, x + 0.02, y + 0.025) for x, y in points]
    for name, (x, y), xy in zip(t.index, points, zip(t.batch_left, t.biology_kept)):
        wide = 0.02 * len(str(name))
        for dx, dy in [(0.03, 0), (-0.03 - wide, 0)] + [(0.03, k * h) for h in np.arange(0.07, 0.6, 0.06) for k in (1, -1)]:
            box = (x + dx, y + dy - 0.025, x + dx + wide, y + dy + 0.025)
            if box[0] > -0.02 and 0 < box[1] and box[3] < 1 and not any(
                    box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3] for o in boxes):
                break
        boxes.append(box)
        ax.annotate(str(name), xy, xytext=(low[0] + (x + dx) * (top[0] - low[0]), low[1] + (y + dy) * (top[1] - low[1])),
                    fontsize=8, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.7) if dy else None)
    _title(ax, "Better methods sit towards the top left", "Batch signal left", "Biology kept")
    _legend(fig, ax, "")
    return fig


from ._plots_more import (SIZES, _nmds, _short, _stress_note, plot_combat_prior, plot_contrast, plot_interactive,  # noqa: E402,F401
                          plot_layout, plot_pvca, plot_ridges, plot_violin, save)
from ._plots_bench import plot_gallery, plot_ranks, plot_robustness, plot_scoreboard, plot_scores  # noqa: E402,F401
