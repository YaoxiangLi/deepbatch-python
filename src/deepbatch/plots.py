"""Static publication figures. Every function returns a matplotlib Figure."""
import numpy as np
import pandas as pd

from .detection import pca_scores
from .model import _matrix, fit_batch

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


def plot_pca(before, labels, after=None, *, title="batch"):
    """PCA coloured by a label, optionally beside the corrected data."""
    sets = [("Before correction", before)] + ([("After correction", after)] if after is not None else [])
    levels = _levels(labels)
    fig, axes = _figure(4.3 * len(sets) + 1, 3.7, ncols=len(sets))
    for ax, (name, data) in zip(axes.flat, sets):
        scores, share = pca_scores(data, 2)
        if scores.shape[1] < 2:
            raise ValueError("PCA plots need at least two components.")
        _scatter(ax, scores.to_numpy(), labels.loc[data.index], levels)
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


def _heat(fig, ax, values, colors, vmin, vmax, label):
    from matplotlib.colors import LinearSegmentedColormap
    im = ax.imshow(values, cmap=LinearSegmentedColormap.from_list("deepbatch", colors), vmin=vmin, vmax=vmax,
                   aspect="auto", interpolation="nearest")
    ax.grid(False)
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
    ref = meta[reference].astype(bool).to_numpy() if reference in meta else np.zeros(len(seq), bool)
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
