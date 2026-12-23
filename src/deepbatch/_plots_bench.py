"""Figures for benchmarks: a table of dots, ranks, scores, robustness, and a map for every method.

The table of dots follows Li et al. 2023 (doi:10.1038/s41467-023-37168-7), and the ranks, scores and robustness
follow Li et al. 2022 (doi:10.1038/s41592-022-01480-9).
"""
import numpy as np
import pandas as pd

from .compare import _long, rank_scores
from .plots import AXIS, COLORS, GRID, INK, MARKERS, SOFT, _caption, _figure, _legend, _levels, _plt, _title


def _mix(colour, other, share):
    """`share` of the other colour in the first."""
    a, b = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (colour, other))
    return "#" + "".join(f"{int(round(v)):02x}" for v in a + share * (b - a))


def _tones(colour):
    """Five steps of one colour, light for the worst and dark for the best."""
    return [_mix(colour, "#ffffff", 0.86), _mix(colour, "#ffffff", 0.55), _mix(colour, "#ffffff", 0.2),
            _mix(colour, "#000000", 0.2), _mix(colour, "#000000", 0.5)]


def _looks(methods):
    """A fixed colour for every method, or one for all when there are too many to tell apart."""
    many = len(methods) > len(COLORS)
    return {m: COLORS[0] if many else COLORS[i] for i, m in enumerate(methods)}


def _scaled(t, lower):
    """Mean value of each method (rows) and criterion (columns), scaled so that the best method has 1, the worst 0."""
    x = t.groupby(["method", "criterion"], sort=False).value.mean().unstack()
    x = x.loc[_levels(t.method), _levels(t.criterion)]
    good = x * np.where(x.columns.isin(lower), -1, 1)
    span = good.max() - good.min()
    return x, ((good - good.min()) / span.where(span > 0)).fillna(1).where(x.notna())


def _overall(scaled, groups):
    """Mean score of each method in every group of criteria, and the mean of these."""
    parts = pd.DataFrame({g: scaled[[c for c in scaled if groups[c] == g]].mean(axis=1)
                          for g in dict.fromkeys(groups[c] for c in scaled)})
    return parts, parts.mean(axis=1)


def _choice(given, results, by, column, items):
    """The group of every criterion, or the family of every method, from an argument or a column of the results."""
    if given is None and column in results:
        given = results.drop_duplicates(by).set_index(by)[column].to_dict()
    given = {} if given is None else dict(given)
    return {i: str(given.get(i, "Other" if given else "")) for i in items}


def plot_scoreboard(results, *, lower=(), groups=None, families=None, values=False):
    """Table of a benchmark with one row per method and one dot per criterion, darker for better.

    results: one row per method, criterion and, if there are several, dataset, with the columns 'method',
    'criterion', 'value' and 'dataset'; or a table with methods in rows and criteria in columns, such as the output
    of `compare_methods`. Values of several datasets are averaged. Colours run from the worst to the best method in
    each column, so they show the order and not how large the differences are; `values=True` writes the values too.
    lower: criteria for which lower values are better.
    groups: optional dict that puts criteria under a common heading, or a column 'group' of the results.
    families: the same for methods, or a column 'family'. Bars show the mean of the scaled scores.
    """
    t = _long(results, lower)
    lower = [lower] if isinstance(lower, str) else list(lower)
    x, score = _scaled(t, lower)
    groups = _choice(groups, results, "criterion", "group", x.columns)
    families = _choice(families, results, "method", "family", x.index)
    parts, overall = _overall(score, groups)
    heads = list(parts)
    unit, letter = 0.27, 0.062  # Inches for one cell and for one letter.
    lines = []  # The rows from top to bottom: a family heading or a method.
    for f in sorted(set(families.values()), key=lambda f: -overall[[m for m in x.index if families[m] == f]].max()):
        members = [m for m in x.index if families[m] == f]
        lines += ([(f, None)] if f else []) + [(f, m) for m in overall[members].sort_values(ascending=False,
                                                                                         kind="stable").index]
    at, places, bars = 1.5, {}, {}  # Horizontal place of the overall bar, the dots and the bar of each group.
    spans = {}
    for g in heads:
        columns = [c for c in x if groups[c] == g]
        start = at + 0.9
        places |= {c: start + i for i, c in enumerate(columns)}
        at = start + len(columns) - 1
        if len(heads) > 1:
            bars[g], at = at + 0.75, at + 2.3
        spans[g] = (start - 0.5, at + 0.5 if len(heads) == 1 else at)
    # A short heading over few columns needs room for its text.
    names = max(len(str(m)) for _, m in lines if m is not None)
    names = max(names, *(len(f) for f in families.values())) * letter / unit + 0.7
    slope = 1.06 * letter * np.sin(np.radians(45)) / unit  # Height and width of one letter of a heading at 45 degrees.
    tall = max(max(len(str(c)) for c in x), 7) * slope + 1.5
    reach = max([places[c] + len(str(c)) * slope + 0.3 for c in x] + [at + 0.4])
    top, bottom = tall + (1.1 if any(heads) else 0), len(lines) + 1.9
    fig, axes = _figure((names + reach + 0.4) * unit, (top + bottom) * unit)
    ax = axes[0, 0]
    ax.set_axis_off()
    ax.set_xlim(-names, reach + 0.4)
    ax.set_ylim(-bottom + 0.4, top)
    ax.set_aspect("equal")
    matplotlib, _ = _plt()
    box = lambda x0, y0, w, h, colour, **k: ax.add_patch(matplotlib.patches.Rectangle((x0, y0), w, h, facecolor=colour,
                                                                                       linewidth=0, **k))
    tones = {g: _tones(COLORS[[1, 0, 2, 6, 3, 4, 5, 7][i % 8]]) for i, g in enumerate(heads)}
    pick = lambda g, v: tones[g][min(4, int(v * 5))]
    odd = False
    for i, (f, m) in enumerate(lines):
        if m is None:
            box(-names, -i - 0.5, names + at + 0.4, 1, "#f5efe3", zorder=0)
            ax.text(-names + 0.2, -i, f, fontsize=8.5, fontweight="bold", color=INK, va="center")
            odd = False
            continue
        if odd:
            box(-names, -i - 0.5, names + at + 0.4, 1, "#f3f3f3", zorder=0)
        odd = not odd
        ax.text(-0.1, -i, m, fontsize=8.5, color=INK, va="center", ha="right")
        box(0.15, -i - 0.32, 1.35 * overall[m], 0.64, _mix("#4a4a4a", "#ffffff", 0.55 * (1 - overall[m])), zorder=2)
        for c in x:
            v, s = x.loc[m, c], score.loc[m, c]
            if np.isnan(s):
                ax.plot([places[c] - 0.15, places[c] + 0.15], [-i, -i], color=AXIS, linewidth=1.2)
                continue
            ax.add_patch(matplotlib.patches.Circle((places[c], -i), 0.38, facecolor=pick(groups[c], s),
                                                   edgecolor="#ffffff" if s >= 0.2 else AXIS, linewidth=0.6, zorder=3))
            if values:
                ax.text(places[c], -i, f"{v:.2g}", fontsize=5.5, ha="center", va="center", zorder=4,
                        color="white" if s >= 0.6 else INK)
        for g, start in bars.items():
            v = parts.loc[m, g]
            if not np.isnan(v):
                box(start, -i - 0.32, 1.35 * v, 0.64, pick(g, v), zorder=2)
    down = lambda x0, y0: ax.add_patch(matplotlib.patches.Polygon([(x0 - 0.15, y0 + 0.12), (x0 + 0.15, y0 + 0.12),
                                                                   (x0, y0 - 0.14)], facecolor=SOFT, linewidth=0))
    for c in x:
        ax.text(places[c], 1.0, c, fontsize=7.8, color=SOFT, rotation=45, rotation_mode="anchor")
        if c in lower:
            down(places[c], 0.7)
    for start in (0.25, *(v + 0.1 for v in bars.values())):
        ax.text(start + 0.2, 1.0, "Overall", fontsize=7.8, color=INK, rotation=45, rotation_mode="anchor", fontweight="bold")
    for g in filter(None, heads):
        left, right = spans[g]
        box(left, tall, right - left, 0.95, tones[g][4])
        size = min(8.5, 8.5 * (right - left - 0.3) * unit / (len(g) * 0.075))
        ax.text((left + right) / 2, tall + 0.46, g, fontsize=size, fontweight="bold", color="white", ha="center", va="center")
    y = -len(lines) - 0.5
    ax.text(-names + 0.2, y, "Worst", fontsize=7.5, color=SOFT, va="center")
    start = -names + 0.2 + 7 * letter / unit
    for k, g in enumerate(heads):
        for j, tone in enumerate(tones[g]):
            ax.add_patch(matplotlib.patches.Circle((start + j * 0.62, y - k * 0.62), 0.26, facecolor=tone,
                                                   edgecolor=AXIS if j == 0 else "white", linewidth=0.5))
    ax.text(start + 5 * 0.62, y, "Best in the column", fontsize=7.5, color=SOFT, va="center")
    notes = ["Lower values are better"] * any(c in lower for c in x) + ["No result; not in the bars"] * bool(score.isna().any(axis=None))
    for k, note in enumerate(notes):
        y0, x0 = y - (len(heads) + k) * 0.8, -names + 0.4
        if note.startswith("Lower"):
            down(x0, y0)
        else:
            ax.plot([x0 - 0.15, x0 + 0.15], [y0, y0], color=AXIS, linewidth=1.2)
        ax.text(x0 + 0.5, y0, note, fontsize=7.5, color=SOFT, va="center")
    ax.set_ylim(y - 0.8 * (len(heads) + len(notes) - 1) - 0.5, top)
    fig.set_size_inches((names + reach + 0.4) * unit, (top - ax.get_ylim()[0]) * unit)
    return fig


def _limits(v):
    """Mean of some values and half the width of its 95% confidence interval."""
    from scipy.stats import t
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    n = len(v)
    return (np.nan, 0) if n == 0 else (v.mean(), t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else 0)


def plot_ranks(results, *, lower=()):
    """Overall accuracy score of every method in every dataset, best method at the top.

    For each dataset and criterion, methods are ranked and the rank is divided by their number, so the best has 1.
    The score of a dataset is the mean over criteria; see `rank_scores`.
    results, lower: as in `plot_scoreboard`, with a column 'dataset'.
    """
    s = rank_scores(results, lower=lower)
    order = s.assign(mean=s.mean(axis=1), mid=s.median(axis=1)).sort_values(["mid", "mean"], ascending=False).index
    colours = _looks(order)
    n = s.shape[1]
    fig, axes = _figure(5.4, max(2.2, 0.3 * len(order) + 1.1))
    ax = axes[0, 0]
    r = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = s.loc[m].dropna().to_numpy()
        low, q1, mid, q3, high = np.percentile(v, [0, 25, 50, 75, 100])
        reach = 1.5 * (q3 - q1)
        low, high = v[v >= q1 - reach].min(), v[v <= q3 + reach].max()
        ax.plot([low, high], [i, i], color=SOFT, linewidth=1, zorder=2)
        ax.barh(i, q3 - q1, left=q1, height=0.62, color=_mix(colours[m], "#ffffff", 0.35), edgecolor=SOFT, linewidth=0.8,
                zorder=3)
        ax.plot([mid, mid], [i - 0.31, i + 0.31], color=INK, linewidth=1.8, zorder=4)
        if n <= 60:
            ax.scatter(v, i + r.uniform(-0.17, 0.17, len(v)), s=9, color=INK, alpha=0.45, linewidth=0, zorder=5)
        else:
            out = v[(v < low) | (v > high)]
            ax.scatter(out, np.full(len(out), i), s=8, color=SOFT, alpha=0.5, linewidth=0, zorder=2, rasterized=True)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 1.03)
    ax.grid(axis="y", visible=False)
    _title(ax, f"All datasets (n = {n})", "Accuracy score (mean rank; 1 = best everywhere)")
    _caption(fig, "Line: median. Box: middle half of the datasets." + (" Dots: datasets." if n <= 60 else ""))
    return fig


def plot_scores(results, *, lower=(), ncols=3):
    """Mean of every criterion for each method, with 95% confidence intervals over the datasets.

    Methods have the same order in all panels, best mean rank first. results, lower: as in `plot_scoreboard`.
    """
    t = _long(results, lower)
    lower = [lower] if isinstance(lower, str) else list(lower)
    order = rank_scores(results, lower=lower).mean(axis=1).sort_values(ascending=False, kind="stable").index
    colours, criteria = _looks(order), _levels(t.criterion)
    n = t.dataset.nunique()
    ncols = min(ncols, len(criteria))
    nrows = -(-len(criteria) // ncols)
    fig, axes = _figure(2.9 * ncols + 0.9, nrows * (0.24 * len(order) + 1), ncols=ncols, nrows=nrows, sharey=True)
    for ax in axes.flat[len(criteria):]:
        ax.set_axis_off()
    for ax, c in zip(axes.flat, criteria):
        part = t[t.criterion == c]
        for i, m in enumerate(order):
            v = part[part.method == m].value.dropna().to_numpy()
            mean, half = _limits(v)
            ax.barh(i, mean, height=0.7, color=_mix(colours[m], "#ffffff", 0.25), zorder=2)
            if half:
                ax.plot([mean - half, mean + half], [i, i], color=INK, linewidth=1.8, zorder=4)
            if 1 < n <= 12:
                ax.scatter(v, np.full(len(v), i), s=26, marker="|", color=SOFT, alpha=0.6, linewidth=0.8, zorder=3)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
        _title(ax, str(c), "Lower is better" if c in lower else "Higher is better")
    if n > 1:
        _caption(fig, f"Bars: mean of {n} datasets. Lines: 95% confidence interval of the mean."
                 + (" Ticks: datasets." if n <= 12 else ""))
    return fig


def plot_robustness(results, along, *, criterion=None, lower=()):
    """How a criterion changes along a setting, such as the number of samples or the strength of the batch effect.

    results: as in `plot_scoreboard`, in the long form, with a further column `along`.
    criterion: which one to draw; it can be left out if there is only one.
    """
    if along not in results:
        raise ValueError(f"Column not found in the results: {along}.")
    options = _levels(results.criterion) if "criterion" in results else [None]
    if criterion is None and len(options) > 1:
        raise ValueError(f"Choose a criterion: {', '.join(map(str, options))}.")
    criterion = options[0] if criterion is None else criterion
    if criterion not in options:
        raise ValueError(f"Unknown criterion '{criterion}'. Choose from: {', '.join(map(str, options))}.")
    t = results if criterion is None else results[results.criterion == criterion]
    number = pd.api.types.is_numeric_dtype(t[along])
    steps = sorted(t[along].unique()) if number else _levels(t[along])
    if len(steps) < 2:
        raise ValueError(f"'{along}' needs at least two values.")
    mean = t.groupby(["method", along], sort=False, observed=True).value.mean().unstack()[steps]
    down = criterion in ([lower] if isinstance(lower, str) else list(lower))
    order = mean.mean(axis=1).sort_values(ascending=down, kind="stable").index
    shown = order[:len(COLORS)]
    fig, axes = _figure(6, 3.7)
    ax = axes[0, 0]
    width = 0.012 * len(shown)
    for m in reversed(order):
        k = order.get_loc(m)
        bright = k < len(COLORS)
        rows = [_limits(t[(t.method == m) & (t[along] == s)].value) for s in steps]
        place = np.arange(len(steps)) + ((k / max(1, len(shown) - 1) - 0.5) * width if bright else 0)
        mid, half = np.array(rows).T
        colour = COLORS[k] if bright else AXIS
        ax.plot(place, mid, color=colour, linewidth=2 if bright else 1, marker=MARKERS[k] if bright else None, markersize=6,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3 if bright else 2)
        if bright:
            ax.vlines(place, mid - half, mid + half, color=colour, linewidth=1.1, zorder=3)
    for k, m in enumerate(shown):
        ax.plot([], [], color=COLORS[k], linewidth=2, marker=MARKERS[k], markersize=6, markeredgecolor="white", label=str(m))
    ax.set_xticks(range(len(steps)), [f"{s:g}" if number else str(s) for s in steps])
    what = "Value" if criterion is None else str(criterion)
    _title(ax, what, str(along), "Lower is better" if down else "Higher is better")
    _legend(fig, ax, "Method")
    _caption(fig, "Points: mean. Lines: 95% confidence interval." + (
        f" The {len(shown)} best methods are coloured." if len(order) > len(shown) else ""))
    return fig


def plot_gallery(sets, labels, group=None, *, scores=None, title="batch", ncols=5):
    """One principal component map for every method, side by side: the truth, no correction and each correction.

    sets: dict of names and samples-by-features tables, such as `CorrectionResult.matrix`.
    labels: batch of every sample (colour). group: optional second label (marker), such as the biology to keep.
    scores: optional dict or Series of names and text or numbers to print under the names.
    """
    from .detection import pca_scores
    if not sets:
        raise ValueError("Supply at least one table.")
    scores = {} if scores is None else dict(scores)
    ncols = min(ncols, len(sets))
    nrows = -(-len(sets) // ncols)
    fig, axes = _figure(1.95 * ncols + 1, 2.05 * nrows + 0.35, ncols=ncols, nrows=nrows)
    for ax in axes.flat[len(sets):]:
        ax.set_axis_off()
    levels = _levels(labels)
    kinds = [None] if group is None else _levels(group)
    many = len(levels) > len(COLORS)
    if len(kinds) > len(MARKERS):
        raise ValueError(f"At most {len(MARKERS)} groups can have their own marker.")
    for ax, (name, data) in zip(axes.flat, sets.items()):
        xy, share = pca_scores(data, 2)
        xy = xy.to_numpy()
        for i, level in enumerate(levels):
            for j, kind in enumerate(kinds):
                on = np.asarray(labels.loc[data.index] == level)
                if group is not None:
                    on = on & np.asarray(group.loc[data.index] == kind)
                ax.scatter(xy[on, 0], xy[on, 1], s=13, color=COLORS[i % len(COLORS)], marker=MARKERS[j], linewidth=0.3,
                           edgecolor="white", alpha=0.6 if many else 0.95, rasterized=len(xy) > 2000)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right"]].set_visible(True)
        for side in ax.spines.values():
            side.set_color(GRID)
        ax.set_facecolor("white")
        text = scores.get(name)
        text = f"{text:.2f}" if isinstance(text, (float, np.floating)) else "" if text is None else str(text)
        ax.set_title(str(name) + ("\n" if text else ""), fontsize=9, color=INK, fontweight="bold")
        if text:
            ax.annotate(text, (0.5, 1), xytext=(0, 3), xycoords="axes fraction", textcoords="offset points", ha="center",
                        fontsize=7.5, color=SOFT)
        ax.set_xlabel("PC1 {:.0%}, PC2 {:.0%}".format(*share), fontsize=7, color=SOFT)
    first = axes.flat[0]
    if not many:
        for i, level in enumerate(levels):
            first.scatter([], [], s=26, color=COLORS[i], label=str(level))
    if group is not None:
        for j, kind in enumerate(kinds):
            first.scatter([], [], s=26, color=SOFT, marker=MARKERS[j], label=str(kind))
    _legend(fig, first, title if group is None else f"{title}, {group.name}")
    if many:
        _caption(fig, f"Colour: {title}. Colours repeat, because there are too many batches.")
    return fig
