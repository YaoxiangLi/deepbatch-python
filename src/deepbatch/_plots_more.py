"""Violins, ridgelines, ComBat's priors, group differences, interactive maps, and files in journal sizes."""
from html import escape
import io
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .design import _encode
from .model import _align, _labels, _matrix, fit_batch
from .plots import AXIS, BLUES, COLORS, GRID, INK, SOFT, _caption, _figure, _legend, _levels, _plt, _sets, _title

DASH = (0, (4, 2.7))


def _short(names, most=24):
    """Long names without their middle, but long enough to tell them apart."""
    names = [str(n) for n in names]
    while True:
        short = [n if len(n) <= most else f"{n[:most // 2 - 2]}...{n[1 - most // 2:]}" for n in names]
        if len(set(short)) == len(set(names)):
            return short
        most += 2


def _present(values):
    """All measured values of a batch or sample."""
    values = values[~np.isnan(values)]
    if len(values) < 2:
        raise ValueError("A batch or sample has fewer than two measured values. Remove it before drawing.")
    return values


def _curve(x, grid):
    """Density of x on an even grid: Gaussian kernel with the default bandwidth of density() in R."""
    low, high = np.percentile(x, [25, 75])
    sd, step = x.std(ddof=1), grid[1] - grid[0]
    width = max(step, 0.9 * (min(sd, (high - low) / 1.34) or sd or abs(x[0]) or 1) * len(x) ** -0.2)
    more = int(np.ceil(4 * width / step))  # Values just outside the grid still count at its ends.
    wide = grid[0] + step * np.arange(-more, len(grid) + more)
    place = (x[(x >= wide[0]) & (x < wide[-1])] - wide[0]) / step
    at = place.astype(int)  # Each value is shared between the two grid points beside it.
    count = np.bincount(at, 1 - place + at, len(wide)) + np.bincount(at + 1, place - at, len(wide))
    return np.exp(-0.5 * ((grid[:, None] - wide) / width) ** 2) @ count / (len(x) * width * np.sqrt(2 * np.pi))


def plot_pvca(before, obs, batch, protected=(), after=None, **options):
    """Share of variation explained by batch and the other factors, from `pvca`, which takes the options."""
    from ._detection_more import pvca
    protected = [protected] if isinstance(protected, str) else list(protected)
    parts = [(name, pvca(x, obs, batch=batch, protected=protected, **options)) for name, x in _sets(before, after)]
    fig, axes = _figure(4.6 * len(parts), 0.42 * len(parts[0][1]) + 1.3, ncols=len(parts), sharex=True)
    for ax, (name, share) in zip(axes.flat, parts):
        colour = [COLORS[1] if t == batch else "#b5b5b5" if t == "residual" else COLORS[0] for t in share.index]
        ax.barh(range(len(share)), share, height=0.55, color=colour)
        for i, v in enumerate(share):
            ax.text(v, i, f" {v:.1%}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(share)), share.index)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.2)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        _title(ax, name, "Share of variation (PVCA)")
    return fig


def plot_layout(plan, by=None, *, columns=12):
    """Where every sample sits: one panel per batch, filled row by row in run order. Q marks QC samples.

    plan: table from `plan_batches`. by: column to colour, for example the group. columns: positions in one row.
    """
    by = by or next((c for c in plan if c not in ("batch", "position", "order", "reference")), None)
    lost = {by, "batch", "position"} - set(plan)
    if lost:
        raise ValueError(f"Columns not found in the plan: {', '.join(map(str, sorted(lost, key=str)))}.")
    qc = plan["reference"].to_numpy(bool) if "reference" in plan else np.zeros(len(plan), bool)
    levels, values = _levels(plan.batch), plan[by]
    number = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values) and values.nunique() > 8
    groups = _levels(values[~qc])
    if not number and len(groups) > len(COLORS):
        raise ValueError(f"'{by}' has more than {len(COLORS)} values. Colour by a column with fewer.")
    rows = int(np.ceil(plan.position.max() / columns))
    across = min(len(levels), 3 if columns <= 12 else 2)
    down = int(np.ceil(len(levels) / across))
    cell = min(0.3, 11 / across / columns)
    fig, axes = _figure(across * (columns * cell + 0.45) + (0.9 if number else 0), down * (rows * cell + 0.5) + 0.65,
                        ncols=across, nrows=down)
    if number:
        import matplotlib as mpl
        scale = mpl.cm.ScalarMappable(mpl.colors.Normalize(values.min(), values.max()),
                                      mpl.colors.LinearSegmentedColormap.from_list("", BLUES[1:]))
    for ax, name in zip(axes.flat, levels):
        here = np.asarray(plan.batch == name)
        y, x = np.divmod(plan.position.to_numpy(int)[here] - 1, columns)
        colour = [GRID if q else scale.to_rgba(v) if number else COLORS[groups.index(v)]
                  for v, q in zip(values[here], qc[here])]
        ax.scatter(x, y, s=(cell * 72 * 0.8) ** 2, c=colour, linewidth=0, marker="s")
        for a, b in zip(x[qc[here]], y[qc[here]]):
            ax.text(a, b, "Q", ha="center", va="center_baseline", fontsize=min(8, cell * 27), color=INK)
        ax.set(xlim=(-0.6, columns - 0.4), ylim=(rows - 0.4, -0.6), aspect="equal", xticks=[],
               yticks=range(rows), yticklabels=[i * columns + 1 for i in range(rows)])
        ax.grid(visible=False)
        ax.spines[:].set_visible(False)
        _title(ax, str(name))
    for ax in axes.flat[len(levels):]:
        ax.set_visible(False)
    if number:
        fig.colorbar(scale, ax=axes, shrink=0.8, label=by)
    else:
        for g in groups:
            axes[0, 0].scatter([], [], s=40, color=COLORS[groups.index(g)], linewidth=0, marker="s", label=str(g))
        _legend(fig, axes[0, 0], by)
    return fig


def plot_violin(before, labels, after=None, *, title="batch"):
    """Shape of all values in each batch, with the median and the middle half marked."""
    sets, levels = _sets(before, after), _levels(labels.loc[before.index])
    parts = [[_present(_matrix(data, allow_missing=True)[np.asarray(labels.loc[data.index] == v)]) for v in levels]
             for _, data in sets]
    grids = [[np.linspace(v.min(), v.max(), 256) for v in row] for row in parts]
    # A batch without any variation has no shape to draw, only a median.
    shapes = [[_curve(v, g) if g[0] < g[-1] else np.zeros(len(g)) for v, g in zip(*row)] for row in zip(parts, grids)]
    top = max(h.max() for row in shapes for h in row) or 1
    rows = len(sets) if len(levels) > 12 else 1  # Many batches need the full width.
    width = 4.6 if rows == len(sets) == 1 and len(levels) <= 12 else 8.6
    names = _short(levels)
    turn = sum(len(n) + 1 for n in names) * 0.07 > width / (len(sets) / rows) - 0.7
    fig, axes = _figure(width, 3.2 * rows + 0.3 + (0.06 * max(map(len, names)) if turn else 0),
                        ncols=len(sets) // rows, nrows=rows, sharex=True, sharey=True)
    for ax, (name, _), row, grid, shape in zip(axes.flat, sets, parts, grids, shapes):
        ax.axhline(np.median(np.concatenate(row)), color=SOFT, linewidth=0.8, linestyle=DASH)
        for i, (v, g, h) in enumerate(zip(row, grid, shape)):
            low, mid, high = np.percentile(v, [25, 50, 75])
            half = 0.45 * h / top
            ax.fill_betweenx(g, i - half, i + half, color=COLORS[i] if len(levels) <= len(COLORS) else "#9c9c9c",
                             alpha=0.55, linewidth=0)
            ax.vlines(i, low, high, color=INK, linewidth=3)
            ax.plot(i, mid, "o", color="white", markeredgecolor=INK, markersize=5)
        ax.set_xticks(range(len(levels)), names, rotation=90 if turn else 0, fontsize=8 if len(levels) <= 40 else 6)
        ax.set_xlim(-0.6, len(levels) - 0.4)
        ax.grid(axis="x", visible=False)
        _title(ax, name if after is not None else "Values", title if ax in axes[-1] else "",
               "Value" if ax in axes[:, 0] else "")
    _caption(fig, "Dot: median. Bar: middle half of the values. Dashed line: median of all batches together.")
    return fig


def plot_ridges(before, labels, after=None, *, rows="sample", max_rows=40, title="batch"):
    """One density curve per sample or per batch, in batch order, with a line at each median.

    rows: 'sample' or 'batch'. Above max_rows, evenly spaced rows are shown.
    """
    if rows not in ("sample", "batch"):
        raise ValueError("rows must be 'sample' or 'batch'.")
    sets, levels = _sets(before, after), _levels(labels.loc[before.index])
    codes = pd.Categorical(labels.loc[before.index], categories=levels).codes
    if rows == "sample":
        owner = np.sort(codes, kind="stable")
        members = list(np.argsort(codes, kind="stable")[:, None])
        names = [before.index[i[0]] for i in members]
    else:
        owner, names, members = np.arange(len(levels)), levels, [np.flatnonzero(codes == i) for i in range(len(levels))]
    note = ""
    if len(names) > max_rows:
        note = f"{max_rows} of {len(names)} {'samples' if rows == 'sample' else 'batches'} shown. "
        keep = np.linspace(0, len(names) - 1, max_rows).astype(int)
        owner, names, members = owner[keep], [names[i] for i in keep], [members[i] for i in keep]
    values = [_matrix(data.loc[before.index], allow_missing=True) for _, data in sets]
    low, high = np.nanpercentile(np.concatenate([v.ravel() for v in values]), [0.1, 99.9])
    if low == high:
        raise ValueError("The values do not vary, so there is no distribution to draw.")
    grid = np.linspace(low, high, 256)
    curves = [[_curve(_present(v[i]), grid) for i in members] for v in values]
    many, batches = len(levels) > len(COLORS), _short(levels)
    lift = (1.9 if len(names) > 8 else 1.3) / max(h.max() for row in curves for h in row)
    fig, axes = _figure(4.3 * len(sets) + 1, max(3, 0.17 * len(names) + 1.3), ncols=len(sets), sharey=True)
    for ax, (name, _), v, row in zip(axes.flat, sets, values, curves):
        for k, (i, h) in enumerate(zip(members, row)):
            colour = "#9c9c9c" if many and rows == "batch" else COLORS[owner[k] % (2 if many else len(COLORS))]
            ax.fill_between(grid, -k, lift * h - k, color=colour, alpha=0.85, linewidth=0, zorder=k + 2,
                            label=batches[owner[k]] if k == 0 or owner[k] != owner[k - 1] else None)
            ax.plot(grid, lift * h - k, color="white", linewidth=0.8, zorder=k + 2)
            mid = np.nanmedian(v[i])
            ax.vlines(mid, -k, lift * np.interp(mid, grid, h) - k, color=INK, linewidth=1, zorder=k + 2)
        ax.set_yticks(-np.arange(len(names)), _short(names), fontsize=8 if len(names) <= 20 else 6.5)
        ax.set_ylim(-len(names) + 0.6, max(1.2, max(lift * h.max() - k for k, h in enumerate(row)) + 0.2))
        ax.set_xlim(low, high)
        ax.grid(axis="y", visible=False)
        _title(ax, name if after is not None else "Values", "Value")
    if many and rows == "sample":  # Two colours in turn, with the batch named beside its samples.
        for i in np.unique(owner):
            ax.annotate(batches[i], (1, -np.flatnonzero(owner == i).mean()), xytext=(4, 0), va="center",
                        xycoords=ax.get_yaxis_transform(), textcoords="offset points", fontsize=7, color=SOFT)
    elif rows == "sample":
        _legend(fig, axes.flat[0], title)
    _caption(fig, note + "Black line: median.")
    return fig


def _monotone(y):
    """Closest nondecreasing sequence (least squares), by pooling neighbours that go down."""
    size = np.ones(len(y))
    while (np.diff(y) < 0).any():
        start = np.flatnonzero(np.r_[True, np.diff(y) >= 0])
        total = np.add.reduceat(size, start)
        y, size = np.add.reduceat(y * size, start) / total, total
    return np.repeat(y, size.astype(int))


def _nmds(d, start, iterations=1000):
    """Nonmetric scaling of a distance matrix (Kruskal's stress 1, by majorisation), with the stress of the map."""
    from scipy.spatial.distance import pdist, squareform
    far = squareform(d, checks=False)
    if not far.any():
        raise ValueError("All samples hold the same values, so there is nothing to map.")
    rank = np.round(far / far.max(), 10)  # Distances that differ only by rounding count as equal.
    order = np.argsort(rank, kind="stable")
    ties = (np.diff(rank[order]) == 0).any()
    x, best, stress = start, start, np.inf
    for _ in range(iterations):
        gap = pdist(x)
        if ties:  # Tied distances may take any order, so use the one that fits best.
            order = np.lexsort((gap, rank))
        fit = np.empty(len(gap))
        fit[order] = _monotone(gap[order])
        now = np.sqrt(((gap - fit) ** 2).sum() / (gap ** 2).sum())
        if stress - now < 1e-6:
            break
        best, stress = x, now
        fit *= np.sqrt((gap ** 2).sum() / (fit ** 2).sum())
        b = -squareform(np.divide(fit, gap, out=np.zeros(len(gap)), where=gap > 0))
        np.fill_diagonal(b, -b.sum(1))
        x = 2 * b @ x / len(d) - x  # The doubled step needs about half as many rounds.
    u, s, _ = np.linalg.svd(best - best.mean(0), full_matrices=False)
    u = u * np.sign(u[np.abs(u).argmax(0), range(u.shape[1])])
    return u * s, stress


def _stress_note(stress):
    """Warns about maps that should not be trusted (limits of Clarke 1993); returns the note under the map."""
    note = ("Stress says how far the map bends the order of the true distances: below 0.1 is good, above 0.2 is "
            "unreliable.")
    if max(stress) > 0.2:
        warnings.warn(f"The NMDS stress is {max(stress):.2f}. Above 0.2, positions on the map are unreliable. Compare "
                      "with method='pcoa', or map fewer samples.", stacklevel=3)
    if min(stress) < 0.001:
        warnings.warn("The NMDS stress is almost zero. This happens with few samples, or when groups lie so far apart "
                      "that the map cannot show distances within them. Use method='pcoa' instead.", stacklevel=3)
        note += " Almost zero means that groups were drawn into single spots, because they are far apart."
    return note


def _combat_estimates(data, obs, batch, protected):
    """Shift and spread of every feature in every batch as ComBat estimates them, before it shrinks them."""
    y = _matrix(data)
    codes, levels = pd.factorize(_labels(obs[batch], data.index))
    cov = _encode(_align(obs[protected], data.index))
    n = np.bincount(codes)
    design = np.column_stack((np.eye(len(n))[codes], cov))
    if len(n) < 2 or n.min() < 2 or np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("ComBat needs two samples in every batch, and a design in which batch and the protected "
                         "covariates can be separated.")
    y = y[:, np.logical_and.reduce([np.ptp(y[codes == i], axis=0) > 0 for i in range(len(n))])]
    if y.shape[1] < 2:
        raise ValueError("ComBat needs at least two features that vary within every batch.")
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    sd = np.sqrt(((y - design @ coef) ** 2).mean(0))
    z = (y - n @ coef[:len(n)] / len(y) - cov @ coef[len(n):]) / sd
    return (list(levels), np.stack([z[codes == i].mean(0) for i in range(len(n))]),
            np.stack([z[codes == i].var(0, ddof=1) for i in range(len(n))]))


def plot_combat_prior(data, obs, batch, protected=(), *, target=None):
    """Whether the parametric version of ComBat fits: its estimates in one batch against the priors it assumes.

    ComBat assumes that the shifts of all features in a batch follow a normal
    distribution and their variances an inverse gamma distribution. These are
    the quantities that `sva::ComBat(prior.plots=TRUE)` draws. target: the batch
    to show; the default is the first.
    """
    from scipy.stats import invgamma, norm
    levels, shift, spread = _combat_estimates(data, obs, batch, [protected] if isinstance(protected, str) else
                                              list(protected))
    target = levels[0] if target is None else target
    if target not in levels:
        raise ValueError(f"Unknown batch '{target}'. Choose from: {', '.join(map(str, levels))}.")
    name = _short(levels)[levels.index(target)]
    shift, spread = (v[levels.index(target)] for v in (shift, spread))
    m, v = spread.mean(), spread.var(ddof=1)
    if min(v, shift.var(ddof=1)) <= 0:
        raise ValueError("All features have the same shift or spread, so ComBat has no prior to fit.")
    shape, rate = 2 + m ** 2 / v, m * (1 + m ** 2 / v)
    normal, gamma = norm(shift.mean(), shift.std(ddof=1)), invgamma(shape, scale=rate)
    n = len(shift)
    p = (np.arange(1, n + 1) - (0.5 if n > 10 else 0.375)) / (n if n > 10 else n + 0.25)
    fig, axes = _figure(8.6, 5.8, ncols=2, nrows=2, width_ratios=[1.35, 1])
    for (left, right), x, prior, what, label in (
            (axes[0], shift, normal, "Shifts", f"Normal prior, mean {normal.mean():.2f}, SD {normal.std():.2f}"),
            (axes[1], spread, gamma, "Spreads (variances)", f"Inverse gamma prior, shape {shape:.1f}, rate {rate:.1f}")):
        pad = 0.5 * x.std(ddof=1)
        grid = np.linspace(x.min() - pad, x.max() + pad, 256)
        if prior is gamma:
            grid = np.linspace(max(0, grid[0]), grid[-1], 256)
        h = _curve(x, grid)
        left.fill_between(grid, 0, h, color=COLORS[0], alpha=0.15, linewidth=0)
        left.plot(grid, h, color=COLORS[0], linewidth=2, label="Estimated")
        left.plot(grid, prior.pdf(grid), color=INK, linewidth=1.5, linestyle=DASH, label=label)
        left.set_ylim(0, 1.32 * max(h.max(), prior.pdf(grid).max()))
        left.legend(frameon=False, fontsize=8, labelcolor=SOFT, loc="upper left")
        _title(left, f"{what} in batch {name}", f"Estimated {what.lower().split()[0][:-1]} of each feature", "Density")
        q = prior.ppf(p)
        right.axline((np.median(q),) * 2, slope=1, color=INK, linewidth=1.5, linestyle=DASH)
        right.scatter(q, np.sort(x), s=12, color=COLORS[0], linewidth=0, rasterized=n > 5000)
        _title(right, "Q-Q plot", "Expected from the prior", "Estimated")
    _caption(fig, "The parametric version of ComBat fits if the curves agree and the dots follow the line. If not, the "
                  "non-parametric version is safer.")
    return fig


def _difference(data, obs, group, others, target, baseline):
    """Group difference of every feature, and its BH-adjusted p-value, from a linear model with other columns."""
    from scipy.stats import t
    from .detection import bh
    x = _matrix(data)
    still = np.ptp(x, axis=0) <= 1e-10 * np.abs(x).max(0)  # Constant, apart from rounding by the correction.
    data = pd.DataFrame(np.where(still, 0, x), data.index, data.columns)
    fit = fit_batch(data, obs[group], obs[others] if others else None)
    c = fit.batch_contrast(target, baseline)
    with np.errstate(divide="ignore", invalid="ignore"):
        return c.estimate, bh(2 * t.sf(np.abs(c.estimate / c.standard_error), fit.residual_df))


def _contrast_table(x, y):
    """Differences before (x) and after (y): whether each is significant, and whether the sign changes."""
    a, b = (np.nan_to_num(q, nan=1) < 0.05 for _, q in (x, y))
    state = np.select([a & b, a, b], ["both", "lost", "gained"], "neither")
    return pd.DataFrame({"before": x[0], "after": y[0], "state": state, "flips": x[0] * y[0] < 0})


def _to_name(t, count, edge):
    """The features that changed most and matter, leaving out those whose names would cover each other."""
    t = t[t.state.isin(["lost", "gained"]) | (t.flips & (t.state == "both"))]
    named = []
    for f in (t.after - t.before).abs().sort_values(ascending=False, kind="stable").index:
        if len(named) < count and all(abs(t.after[f] - t.after[g]) > 0.09 * edge for g in named):
            named.append(f)
    return named


def plot_contrast(before, obs, batch, group, after, *, protected=(), target=None, baseline=None, label=5):
    """Difference between two groups before and after correction, one point per feature: the check for lost or
    invented biology.

    The left panel compares with the data before correction as they are, batch
    effect included. The right panel compares with a model of those data that
    includes batch, which is the analysis to prefer for testing. Points off the
    line there are differences that the correction removed or made up.
    target, baseline: the groups; the default is the two largest, the later minus the earlier.
    protected: further covariates for all models. label: how many of the most changed features to name.
    """
    protected = [protected] if isinstance(protected, str) else list(protected)
    if set(after.index) != set(before.index) or set(after.columns) != set(before.columns):
        raise ValueError("The data before and after correction must hold the same samples and features.")
    after, meta = after.loc[before.index, before.columns], obs.loc[before.index]
    values = _labels(meta[group], before.index)
    levels = _levels(values)
    if len(levels) < 2 or (pd.api.types.is_numeric_dtype(values) and len(levels) > 10):
        raise ValueError(f"'{group}' must hold at least two groups of samples, not a measurement.")
    size = values.value_counts().reindex(levels).to_numpy()
    first, last = np.sort(np.argsort(-size, kind="stable")[:2])
    baseline = levels[first] if baseline is None else baseline
    target = levels[last] if target is None else target
    if target == baseline or not {target, baseline} <= set(levels):
        raise ValueError(f"Choose two different groups: {', '.join(map(str, levels))}.")
    others = [p for p in protected if p not in (group, batch)]
    meta = meta.assign(**{batch: meta[batch].astype("category")})
    y = _difference(after, meta, group, others, target, baseline)
    panels = [("Batch ignored", _difference(before, meta, group, others, target, baseline))]
    note = "Significant: BH q below 0.05. Crosses change sign. "
    try:
        panels.append(("Batch in the model", _difference(before, meta, group, [*others, batch], target, baseline)))
        note += ("Left: distance from the line includes the batch effect that was removed. Right: distance from the "
                 "line is lost or invented biology. Features on the line that become significant show that tests on "
                 "corrected data are too optimistic.")
    except ValueError:
        note += ("Batch and group cannot be separated in this design, so a change can be a removed batch effect or "
                 "lost biology.")
    looks = {"neither": (AXIS, "neither"), "both": (SOFT, "before and after"), "lost": (COLORS[1], "only before (lost)"),
             "gained": (COLORS[0], "only after (gained)")}
    fig, axes = _figure(4 * len(panels) + 1.4, 4.7, ncols=len(panels), sharex=True, sharey=True)
    edge = 1.1 * max(np.abs(v).max() for v in (y[0], *(x[0] for _, x in panels))) or 1
    pair = " minus ".join(_short([target, baseline]))
    box = dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.8)
    for ax, (name, x) in zip(axes.flat, panels):
        t = _contrast_table(x, y)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.axvline(0, color=AXIS, linewidth=0.8)
        ax.plot([-edge, edge], [-edge, edge], color=SOFT, linewidth=1.2, linestyle=DASH)
        for state, (colour, text) in looks.items():
            loud = state in ("lost", "gained")
            for flips, marker in ((False, "o"), (True, "X")):
                part = t[(t.state == state) & (t.flips == flips)]
                ax.scatter(part.before, part.after, s=26 if loud else 14, color=colour, marker=marker,
                           edgecolor="white", linewidth=0.4 if loud else 0.2, zorder=4 if loud else 3,
                           rasterized=len(t) > 5000, label=None if flips else text)
        named = _to_name(t, label, edge)
        for f, text in zip(named, _short(named)):
            side = 1 if t.before[f] > 0 else -1  # Outwards, unless the name would leave the panel.
            side *= 1 if abs(t.before[f]) + 0.035 * edge * len(text) < edge else -1
            ax.annotate(text, (t.before[f], t.after[f]), xytext=(5 * side, 0), textcoords="offset points", va="center",
                        ha="left" if side > 0 else "right", fontsize=7, color=INK, zorder=5, bbox=box)
        with np.errstate(invalid="ignore"):
            r = np.corrcoef(t.before, t.after)[0, 1]
        ax.text(0.03, 0.97, f"Correlation {r:.2f}\nLost {(t.state == 'lost').sum()}, gained {(t.state == 'gained').sum()}\n"
                f"Change sign: {t.flips.sum()} ({(t.flips & (t.state != 'neither')).sum()} significant)",
                transform=ax.transAxes, va="top", fontsize=8, color=INK, linespacing=1.4, zorder=6, bbox=box)
        ax.set_xlim(-edge, edge)
        ax.set_ylim(-edge, edge)
        ax.set_aspect("equal")
        _title(ax, name, f"Difference before correction\n{pair}",
               f"Difference after correction\n{pair}" if ax is axes[0, 0] else "")
    _legend(fig, axes[0, 0], "Significant")
    _caption(fig, note)
    return fig


SYMBOLS = ["circle", "triangle-up", "square", "diamond", "triangle-down", "cross", "x", "star"]
SYMBOLS_3D = ["circle", "square", "diamond", "cross", "x", "circle-open", "square-open", "diamond-open"]


def _hover(meta, columns):
    """Name and metadata of every sample as hover text."""
    def show(v):
        return "missing" if pd.isna(v) else f"{v:.6g}" if isinstance(v, (float, np.floating)) else escape(str(v))
    lines = [[f"<b>{escape(str(i))}</b>" for i in meta.index]]
    lines += [[f"{escape(str(c))}: {show(v)}" for v in meta[c]] for c in columns]
    return ["<br>".join(parts) for parts in zip(*lines)]


def plot_interactive(before, obs, by="batch", after=None, *, dimensions=2, method="pca", hover=None, path=None):
    """Map to explore in a browser: point at a sample to see its name and metadata, click the legend to hide a group.

    by: any column of obs; a numeric column gets a colour scale.
    dimensions: 2 or 3. method: 'pca', or 'none' to draw the first columns of an
    embedding you already have, such as the output of `integrate`.
    hover: columns to show, by default the first 12. path: optional HTML file to
    write. It holds everything it needs and opens without an internet connection.
    Returns a plotly Figure.
    """
    from .detection import pca_scores
    from .integration import _module
    go = _module("plotly.graph_objects", "interactive")
    if dimensions not in (2, 3):
        raise ValueError("dimensions must be 2 or 3.")
    if method not in ("pca", "none"):
        raise ValueError("Unknown method. Use 'pca', or 'none' for an embedding you already have.")
    columns = [by] + [c for c in obs if c != by][:11] if hover is None else [hover] if isinstance(hover, str) else list(hover)
    unknown = [str(c) for c in [by, *columns] if c not in obs]
    if unknown:
        raise ValueError(f"Columns not found in obs: {', '.join(unknown)}.")
    text = np.array(_hover(obs.loc[before.index], columns), dtype=object)
    values = obs.loc[before.index, by]
    seen, levels = values.notna().to_numpy(), _levels(values.dropna())
    scale = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values) and len(levels) > len(COLORS)
    groups = [(str(by), seen)] if scale else [(n, (values == v).to_numpy(bool, na_value=False))
                                              for n, v in zip(_short(levels, 36), levels)]
    groups += [("missing", ~seen)] * (not seen.all())
    symbols = SYMBOLS if dimensions == 2 else SYMBOLS_3D
    sets, traces, layout = _sets(before, after), [], {}
    look = dict(gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=SOFT, size=11))
    for k, (name, data) in enumerate(sets):
        if method == "pca":
            scores, share = pca_scores(data, dimensions)
            axis = [f"PC{i + 1} ({v:.0%})" for i, v in enumerate(share)]
        else:
            scores = data.iloc[:, :dimensions]
            axis = [str(c) for c in scores]
        if scores.shape[1] < dimensions:
            raise ValueError(f"A map in {dimensions} dimensions needs at least {dimensions} components.")
        xyz, end = _matrix(scores.loc[before.index]).T, str(k + 1) if k else ""
        domain = [0, 1] if len(sets) == 1 else [0.54 * k, 0.46 + 0.54 * k]
        where = (dict(type="scattergl" if len(values) > 5000 else "scatter", xaxis="x" + end, yaxis="y" + end)
                 if dimensions == 2 else dict(type="scatter3d", scene="scene" + end))
        for i, (label, on) in enumerate(groups):
            # Beyond eight groups the symbol tells apart groups that share a colour.
            marker = dict(size=8 if dimensions == 2 else 5, line=dict(width=0.6, color="white"), opacity=0.9,
                          color=COLORS[i % 8], symbol=symbols[(i + i // 8) % 8])
            if not seen[on].any():
                marker.update(color="#9c9c9c", symbol="circle")
            elif scale:
                marker.update(color=values[seen].to_numpy(float), symbol="circle", showscale=k == 0,
                              colorscale=[[j / 4, c] for j, c in enumerate(BLUES[1:])], cmin=float(values.min()),
                              cmax=float(values.max()), colorbar=dict(title=dict(text=escape(str(by))), len=0.7))
            traces.append(dict(**dict(zip("xyz", xyz[:, on])), **where, mode="markers", marker=marker, name=escape(label),
                               legendgroup=label, showlegend=k == 0 and not (scale and i == 0), hoverinfo="text",
                               text=list(text[on])))
        axes = [dict(look, title=dict(text=escape(a), font=dict(color=SOFT, size=12))) for a in axis]
        if dimensions == 2:
            layout |= {"xaxis" + end: dict(axes[0], domain=domain, anchor="y" + end, automargin=True),
                       "yaxis" + end: dict(axes[1], anchor="x" + end, automargin=True)}
        else:
            layout["scene" + end] = dict(zip(("xaxis", "yaxis", "zaxis"), axes), domain=dict(x=domain), aspectmode="cube",
                                         camera=dict(eye=dict(x=1.8, y=1.8, z=1.2), center=dict(x=0, y=0, z=-0.15)))
        layout.setdefault("annotations", []).append(dict(
            text=f"<b>{name if after is not None else 'PCA' if method == 'pca' else 'Map'}</b>", x=domain[0], y=1, xref="paper",
            yref="paper", xanchor="left", yanchor="bottom", showarrow=False, font=dict(color=INK, size=14)))
    fig = go.Figure(data=traces, layout=dict(
        layout, template="none", paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=60, r=20, t=50, b=60),
        font=dict(family="Arial, Helvetica, sans-serif", color=INK), hoverlabel=dict(bgcolor="white", align="left"),
        legend=dict(title=dict(text=escape(str(by))), itemsizing="constant", font=dict(color=SOFT))))
    if path is not None:
        fig.write_html(path, include_plotlyjs=True, config=dict(displaylogo=False, responsive=True))
    return fig


# Width and greatest height in mm, smallest and largest text in points, from the author guidelines in December 2026.
# Nature: https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/
#   and https://www.nature.com/documents/nature-final-artwork.pdf (1.5 columns: 120 or 136 mm)
# Science: https://www.science.org/content/page/instructions-preparing-revised-manuscript (1, 2 and 3 columns)
# Cell Press: https://www.cell.com/information-for-authors/figure-guidelines (1.5 columns: 114 mm)
# PLOS: https://journals.plos.org/plosone/s/figures (text column and page width)
SIZES = {"nature-single": (89, 170, 5, 7), "nature-double": (183, 170, 5, 7),
         "science-single": (57, None, 5, 7), "science-double": (121, None, 5, 7), "science-full": (184, None, 5, 7),
         "cell-single": (85, 200, 6, 8), "cell-double": (174, 200, 6, 8),
         "plos-single": (132, 222, 8, 12), "plos-double": (190.5, 222, 8, 12)}


def _resizer(fig):
    """A function that scales the text, lines and markers of a figure from the sizes they have now."""
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text
    texts = [(t, t.get_fontsize()) for t in fig.findobj(Text)]
    ticks = [(a, a.get_ticklabels()[0].get_fontsize()) for ax in fig.axes for a in (ax.xaxis, ax.yaxis) if a.get_ticklabels()]
    lines = [(v, v.get_linewidth(), v.get_markersize()) for v in fig.findobj(Line2D)]
    edges = [(v, np.asarray(v.get_linewidth(), float)) for kind in (Collection, Patch) for v in fig.findobj(kind)]
    dots = [(v, np.asarray(v.get_sizes(), float)) for v in fig.findobj(Collection) if hasattr(v, "get_sizes")]

    def resize(scale, least=0, thin=0):
        for axis, size in ticks:  # For ticks that appear only at the new size.
            axis.set_tick_params(labelsize=max(least, scale * size))
        for t, size in texts:
            t.set_fontsize(max(least, scale * size))
        for v, width, mark in lines:
            v.set_linewidth(max(thin, scale * width) if width else 0)
            v.set_markersize(scale * mark)
        for v, width in edges:
            v.set_linewidth(np.where(width > 0, np.maximum(thin, scale * width), 0))
        for v, size in dots:
            v.set_sizes(scale ** 2 * size)
    return resize, max([size for t, size in texts if t.get_text()], default=10)


def _crowded(fig):
    """Whether titles, labels, notes or legends cover each other, leave the page or are wider than their panel."""
    fig.draw_without_rendering()
    page = fig.bbox
    texts = [t for ax in fig.axes for t in (ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label)]
    boxes = [t.get_window_extent().padded(-1) for t in [*texts, *fig.texts] if t.get_text() and t.get_visible()]
    boxes += [v.get_window_extent().padded(-1) for v in fig.legends]
    inside = [(v, ax) for ax in fig.axes for v in [*ax.texts, *filter(None, [ax.get_legend()])]]
    ticks = [[t.get_window_extent() for t in ax.get_xticklabels() if t.get_text()] for ax in fig.axes]
    return (any(b.x0 < 0 or b.y0 < 0 or b.x1 > page.x1 or b.y1 > page.y1 for b in boxes)
            or any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])
            or any(a.overlaps(b) for row in ticks for a, b in zip(row, row[1:]))
            or any(v.get_window_extent().width > ax.bbox.width for v, ax in inside))


def save(fig, path, size, *, height=None, dpi=600):
    """Write a figure in a journal's column width, with text that is readable at that size.

    size: a name from SIZES, such as 'nature-single' or 'cell-double', or a width
    in millimetres. height: also in millimetres; by default it follows the figure.
    The ending of path sets the format: .pdf (editable text, embedded fonts),
    .svg (text as outlines, so no font is needed), .png or .tiff (at `dpi`).
    The figure itself is left as it was.
    """
    matplotlib, Figure = _plt()
    if not isinstance(fig, Figure):
        raise TypeError("save takes a matplotlib figure. plot_interactive writes its own file: use its path argument.")
    if isinstance(size, str) and size not in SIZES:
        raise ValueError(f"Unknown size '{size}'. Give a width in millimetres or one of: {', '.join(SIZES)}.")
    width, tallest, least, most = SIZES[size] if isinstance(size, str) else (float(size), None, 6, 8)
    kind = Path(path).suffix.lower().lstrip(".")
    kind = "tiff" if kind == "tif" else kind
    if kind not in ("pdf", "svg", "png", "tiff"):
        raise ValueError("The file name must end in .pdf, .svg, .png or .tiff.")
    if not 20 <= width <= 1000:
        raise ValueError("The width must be between 20 and 1000 millimetres.")
    old = fig.get_size_inches().copy()
    resize, largest = _resizer(fig)
    scale = min(1, most / largest)
    if height is None:
        # Text shrinks less than a narrow column does, so the height follows the text.
        height = 25.4 * old[1] * min(1, max(scale, width / 25.4 / old[0]))
        height = min(height, tallest or height)
    elif tallest and height > tallest:
        warnings.warn(f"The figure is {height:.0f} mm high, more than the {tallest} mm this journal allows.", stacklevel=2)
    try:
        resize(scale, least, 0.25)
        fig.set_size_inches(width / 25.4, height / 25.4)
        # Arial or a font with the same widths if there is one. Type 42 keeps text editable; journals refuse type 3.
        with matplotlib.rc_context({"font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                                    "pdf.fonttype": 42, "svg.fonttype": "path"}), warnings.catch_warnings():
            warnings.filterwarnings("ignore", "constrained_layout not applied")
            crowded = _crowded(fig)
            if kind in ("pdf", "svg"):
                fig.savefig(path, format=kind, dpi=dpi)
            else:
                from PIL import Image
                buffer = io.BytesIO()
                fig.savefig(buffer, format="png", dpi=dpi)
                # Journals refuse images with a transparency channel.
                Image.open(buffer).convert("RGB").save(path, format=kind.upper(), dpi=(dpi, dpi),
                                                       **({"compression": "tiff_lzw"} if kind == "tiff" else {}))
    finally:
        resize(1)
        fig.set_size_inches(old)
    if crowded:
        warnings.warn(f"At {width:g} mm, labels cover each other or are cut off. Use a wider size, or a figure with "
                      "fewer panels.", stacklevel=2)
    return Path(path)
