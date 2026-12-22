"""Cytometry: correction inside clusters of similar cells."""
import numpy as np
import pandas as pd
from scipy.cluster.vq import vq
from scipy.stats import rankdata

from ._table import CORRECT_METHODS
from .design import _encode
from .model import _labels


def _within_batches(x, codes, scaling):
    """Each marker as z-scores or ranks inside its batch, so that cells of all batches can be clustered together."""
    out = np.zeros_like(x)
    for i in np.unique(codes):
        part = x[codes == i]
        vary = np.ptp(part, axis=0) > 0
        part = part[:, vary]
        out[np.ix_(codes == i, vary)] = (rankdata(part, axis=0) / len(part) if scaling == "rank" else
                                         (part - part.mean(0)) / part.std(0, ddof=1))
    return out


def _som(z, grid, seed=None, *, rounds=20):
    """Nearest node of a self-organising map for every row, by Kohonen's batch rule.

    The nodes start as a flat sheet along the two main directions of the rows, or at random rows if a seed is given.
    Every round moves each node to the mean of the rows that are nearest to it or to its neighbours on the grid.
    Neighbours count less the further away they are, and the neighbourhood shrinks to the node itself.
    """
    grid = np.sort(grid)[::-1]
    place = np.argwhere(np.ones(grid))
    apart = np.abs(place[:, None] - place).max(2)
    if seed is None:
        off = z - z.mean(0)
        size, axes = np.linalg.eigh(off.T @ off / len(z))
        main = (axes * np.sqrt(np.maximum(size, 0)))[:, :-3:-1]
        nodes = z.mean(0) + (2 * place / np.maximum(grid - 1, 1) - 1) @ main.T
    else:
        nodes = z[np.random.default_rng(seed).choice(len(z), len(place), replace=False)]
    for radius in np.linspace(np.quantile(apart, 2 / 3), 0, rounds):
        nearest = vq(z, nodes)[0]
        near = np.maximum(1 - apart / (radius + 1), 0)
        rows = near @ np.bincount(nearest, minlength=len(nodes))
        total = near @ np.stack([np.bincount(nearest, column, len(nodes)) for column in z.T], axis=1)
        nodes[rows > 0] = (total[rows > 0].T / rows[rows > 0]).T
    return vq(z, nodes)[0]


@np.errstate(divide="ignore", invalid="ignore")
def _cluster_combat(y, batch, cov):
    """ComBat for the cells of one cluster, step by step as sva::ComBat does it, and kept inside the range of y.

    batch: indicator columns. cov: covariate columns. As in sva, markers that do not vary inside a batch stay as they
    are, and one batch with a single cell means that only levels are adjusted. Returns None where nothing can be
    estimated.
    """
    size = batch.sum(0)
    several = batch[:, size > 1].astype(bool)
    vary = np.logical_and.reduce([np.ptp(y[rows], axis=0) > 0 for rows in several.T]) if several.size else np.zeros(1)
    if len(size) < 2 or vary.sum() < 2:
        return None
    x, k = y[:, vary], len(size)
    design = np.column_stack((batch, cov))
    coef = np.linalg.lstsq(design, x, rcond=None)[0]
    base = size / len(x) @ coef[:k] + cov @ coef[k:]
    sd = np.sqrt(((x - design @ coef) ** 2).mean(0))
    fixed = np.empty_like(x)
    for rows in batch.T.astype(bool):
        s, n = (x[rows] - base[rows]) / sd, rows.sum()
        shift = level = s.mean(0)
        centre, wide = level.mean(), level.var(ddof=1)
        spread, change = np.ones_like(level), 1
        if size.min() == 1:
            shift, change = (wide * level + centre) / (wide + 1), 0
        else:
            spread = s.var(0, ddof=1)
            m, v = spread.mean(), spread.var(ddof=1)
            a, b = 2 + m ** 2 / v, m + m ** 3 / v
        while change > 1e-4:  # The stopping rule of sva, which ignores the sign of the shift.
            new = (wide * n * level + spread * centre) / (wide * n + spread)
            newer = (0.5 * ((s - new) ** 2).sum(0) + b) / (n / 2 + a - 1)
            change = max((np.abs(new - shift) / shift).max(), (np.abs(newer - spread) / spread).max())
            shift, spread = new, newer
        fixed[rows] = (s - shift) / np.sqrt(spread) * sd + base[rows]
    out = y.copy()
    out[:, vary] = np.clip(fixed, x.min(0), x.max(0))
    return out


def _cycombine(x, codes, cov, clusters):
    """ComBat inside each cluster of cells. Ported from the cyCombine R package (MIT, copyright 2020 Lars Rønn Olsen).

    A covariate is used in a cluster when all its levels occur there, at least five cells per level lie outside the
    largest one, and batch does not explain it. Returns the values and marks the cells whose cluster was corrected,
    used all covariates, and has two cells or more from each of its batches.
    """
    terms = []
    for name in () if cov is None else cov:
        numeric = pd.api.types.is_numeric_dtype(cov[name]) and not pd.api.types.is_bool_dtype(cov[name])
        if cov[name].nunique() > 1:
            terms.append((_encode(cov[[name]]), None if numeric else pd.factorize(cov[name])[0]))
    out, done, covered, repeated = x.copy(), *np.ones((3, len(x)), bool)
    for c in np.unique(clusters):
        i = np.flatnonzero(clusters == c)
        batch = (codes[i, None] == np.unique(codes[i])).astype(float)
        design = batch
        for columns, levels in terms:
            wider = np.column_stack((design, columns[i]))
            enough = levels is None or len(i) - np.bincount(levels[i]).max() >= 5 * (levels.max() + 1)
            if enough and np.linalg.matrix_rank(wider) == wider.shape[1]:
                design = wider
            else:
                covered[i] = False
        y = _cluster_combat(x[i], batch, design[:, batch.shape[1]:])
        repeated[i] = batch.sum(0).min() > 1
        done[i] = y is not None and np.isfinite(y).all()
        if done[i[0]]:
            out[i] = y
    return out, done, covered, repeated


def _cell_labels(clusters, s):
    """Whole numbers for the user's own clusters: labels in the order of the cells, or a column of obs."""
    if isinstance(clusters, str):
        if clusters not in s.obs:
            raise ValueError(f"There is no column '{clusters}' in obs.")
        clusters = s.obs[clusters]
    labels = _labels(clusters, s.data.index) if isinstance(clusters, pd.Series) else np.asarray(clusters)
    codes = pd.factorize(labels)[0]
    if len(codes) != len(s.x) or codes.min() < 0:
        raise ValueError("`clusters` needs one label for every cell.")
    return codes


@CORRECT_METHODS.add("cycombine", "Cytometry: ComBat inside clusters of similar cells (cyCombine)")
def _run_cycombine(s, grid=(8, 8), scaling="zscore", clusters=None, seed=None):
    """clusters: a column of obs or one label per cell. seed: starts the map at random cells, which shows how far the
    result depends on the map; without it the clusters are always the same."""
    if s.design.status == "confounded":
        raise ValueError("'cycombine' cannot separate batch from the protected covariates here: they are confounded.")
    if s.x.shape[1] < 2:
        raise ValueError("'cycombine' needs at least two markers.")
    if scaling not in ("zscore", "rank"):
        raise ValueError("`scaling` must be 'zscore' or 'rank'.")
    if clusters is not None:
        clusters = _cell_labels(clusters, s)
    elif np.shape(grid) != (2,) or min(grid) < 1:
        raise ValueError("`grid` needs two whole numbers, such as (8, 8).")
    elif len(s.x) < 10 * grid[0] * grid[1]:
        raise ValueError(f"'cycombine' needs at least {10 * grid[0] * grid[1]} cells for a map of {grid[0]} by "
                         f"{grid[1]} nodes. Choose a smaller `grid`, or 'combat' if the samples are not cells.")
    else:
        clusters = _som(_within_batches(s.x, s.codes, scaling), grid, seed)
    y, done, covered, repeated = _cycombine(s.x, s.codes, s.cov, clusters)
    if not done.any():
        raise ValueError("'cycombine' could not correct any cluster: none holds several cells from two batches and two "
                         "markers that vary. Clusters found on uncorrected data often follow the batches; without "
                         "`clusters`, the method finds its own.")
    found = len(np.unique(clusters[done]))
    s.notes.append(f"Cells were corrected inside {found} cluster{'s' * (found > 1)}.")
    for text, cells in (
            ("Left as they were, because their cluster holds one batch only or too few cells", ~done),
            ("Corrected without full protection of biology, because in their cluster a group is missing, rare or found "
             "in one batch only", done & ~covered),
            ("Shifted only, and less than usual, because their cluster holds a single cell of some batch",
             done & ~repeated)):
        if cells.any():
            s.notes.append(f"{text}: {cells.sum()} of {len(cells)} cells.")
    flat = np.any([np.ptp(s.x[s.codes == b], axis=0) == 0 for b in np.flatnonzero(np.bincount(s.codes) > 1)], axis=0)
    if flat.any():
        s.notes.append("Some markers hold a single value in a whole batch and were not aligned with it: "
                       f"{', '.join(map(str, s.data.columns[flat]))}.")
    if s.x.max() > 50:
        s.notes.append(f"The largest value is {s.x.max():.0f}. Transform raw intensities first, for example with "
                       "prepare(matrix, obs, 'cytometry').")
    return y
