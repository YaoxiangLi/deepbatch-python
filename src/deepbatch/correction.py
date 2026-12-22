"""Calibration-only estimation and frozen transforms for known batches."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .model import fit_batch, _matrix, _align

METHODS = ("identity", "additive", "reference", "combat", "qc_drift")


def _levels(obs, names):
    """Observed categories of each covariate. Sorted, because the first is the baseline and R must pick the same."""
    return {k: sorted(pd.unique(obs[k]), key=str) for k in names
            if pd.api.types.is_bool_dtype(obs[k]) or not pd.api.types.is_numeric_dtype(obs[k])}


def _covariates(obs, names, levels):
    cov = obs[list(names)].copy()
    if cov.isna().any().any():
        raise ValueError("Missing protected covariates.")
    for name, categories in levels.items():
        if not cov[name].isin(categories).all():
            raise ValueError(f"Unseen protected level in {name}.")
        cov[name] = pd.Categorical(cov[name].astype(object), categories=categories)
    return pd.get_dummies(cov, drop_first=True, dtype=float).to_numpy(float) if names else np.empty((len(obs), 0))


@dataclass
class Correction:
    method: str
    columns: pd.Index
    batches: pd.Index
    state: dict

    def transform(self, matrix, obs):
        y = _matrix(matrix)
        obs = _align(obs[["batch", *self.state.get("names", ()),
                          *(["order"] if self.method == "qc_drift" else [])]], matrix.index)
        if not matrix.columns.equals(self.columns) or not obs.batch.isin(self.batches).all():
            raise ValueError("Transform requires matching features and calibrated batches.")
        s = self.state
        code = self.batches.get_indexer(obs.batch)
        if self.method in ("additive", "reference"):
            y = y - s["offset"][code]
        elif self.method == "combat":
            cov = _covariates(obs, s["names"], s["levels"])
            mean = s["grand"] + cov @ s["coef"]
            out = ((y - mean) / s["sd"] - s["gamma"][code]) / np.sqrt(s["delta"][code]) * s["sd"] + mean
            y = np.where((code == s["reference"])[:, None], y, out)
        elif self.method == "qc_drift":
            y = y.copy()
            for batch, part in obs.groupby("batch", observed=True):
                t = part.order.to_numpy(float)
                if not np.isfinite(t).all():
                    raise ValueError("Run order must be finite.")
                grid, curve = s["curves"][batch]
                # Clamp beyond the calibrated injection range.
                i = np.clip(np.searchsorted(grid, t), 1, len(grid)-1)
                w = np.clip((t-grid[i-1])/(grid[i]-grid[i-1]), 0, 1)[:, None]
                y[obs.index.get_indexer(part.index)] -= (1-w)*curve[i-1]+w*curve[i]-s["target"]
        return pd.DataFrame(y, index=matrix.index, columns=self.columns)


def _empirical_bayes(z, code, mean_only=False, parametric=True, reference=None):
    """Shift and variance of each batch (rows) in standardised data, pulled towards those of the other features.

    parametric: the shifts of a batch follow a normal and the variances an inverse gamma distribution. Otherwise
    each feature gets the average of the other features' estimates, weighted by how well they explain its values.
    """
    shape = code.max() + 1, z.shape[1]
    gamma, delta = np.zeros(shape), np.ones(shape)
    for i in range(len(gamma)):
        if i == reference:
            continue
        rows = z[code == i]
        size = len(rows)
        g = rows.mean(axis=0)
        d = np.ones_like(g) if mean_only else rows.var(axis=0, ddof=1)
        gm, gv, dm, dv = g.mean(), g.var(ddof=1), d.mean(), d.var(ddof=1)
        if not parametric:
            gamma[i], delta[i] = _weighted_estimates(rows, g, d)
            continue
        if mean_only:
            gamma[i] = (gv*g+gm)/(gv+1)  # As in sva, which counts the batch as a single sample here.
            continue
        if min(gv, dv, dm)<=0:
            raise ValueError("Degenerate empirical Bayes prior.")
        a, b = 2+dm**2/dv, dm*(1+dm**2/dv)
        gs, ds = g, d
        for _ in range(1000):
            ng = (gv*size*g+ds*gm)/(gv*size+ds)
            nd = (.5*((rows-ng)**2).sum(axis=0)+b)/(size/2+a-1)
            change = max(np.max(abs(ng-gs)/np.maximum(abs(gs), 1e-12)),
                         np.max(abs(nd-ds)/np.maximum(ds, 1e-12)))
            gs, ds = ng, nd
            if change < 1e-5:
                break
        else:
            raise ValueError("ComBat posterior iteration failed to converge.")
        gamma[i], delta[i] = gs, ds
    return gamma, delta


def _weighted_estimates(rows, g, d):
    """Likelihood-weighted averages of the shifts g and variances d of all other features."""
    size, within = len(rows), ((rows - g) ** 2).sum(axis=0)
    d = np.maximum(d, np.finfo(float).tiny)
    out = np.empty((2, len(g)))
    for part in np.array_split(np.arange(len(g)), len(g) ** 2 // 10**7 + 1):
        # Logarithms, because the likelihoods themselves fall below the smallest number in large batches.
        fit = -(within[part, None] + size * (g[part, None] - g) ** 2) / (2 * d) - size / 2 * np.log(d)
        fit[np.arange(len(part)), part] = -np.inf
        weight = np.exp(fit - fit.max(axis=1, keepdims=True))
        out[:, part] = np.stack((weight @ g, weight @ d)) / weight.sum(axis=1)
    return out


def _fit_combat(y, obs, batches, names, *, reference_batch=None, mean_only=False, parametric=True, penalty=None):
    levels = _levels(obs, names)
    cov = _covariates(obs, names, levels)
    code = batches.get_indexer(obs.batch)
    n = np.bincount(code)
    k, ref = len(n), None
    if k < 2:
        raise ValueError("At least two observed batches are required.")
    if min(n) < 2 and not mean_only:
        raise ValueError("ComBat needs two samples in every batch to compare their spread. Set mean_only=True to "
                         "correct the shifts alone.")
    if reference_batch is not None:
        ref = batches.astype(str).get_indexer([str(reference_batch)])[0]
        if ref < 0:
            raise ValueError(f"The reference batch '{reference_batch}' is not in the data. The batches are: "
                             f"{', '.join(map(str, batches))}.")
        if n[ref] < 2:
            raise ValueError("The reference batch needs at least two samples, because the spread is measured in it.")
    design = np.column_stack((np.eye(k)[code], cov))
    rank = np.linalg.matrix_rank(design)
    if penalty is None and rank < design.shape[1]:
        if rank - np.linalg.matrix_rank(np.column_stack((np.ones(len(y)), cov))) < k - 1:
            raise ValueError("ComBat cannot separate batch from the protected covariates in this design. 'recombat' "
                             "still runs, but it then divides the two by a penalty and not by evidence.")
        raise ValueError("Some protected covariates repeat each other. Keep one of them, or use 'recombat'.")
    if len(y) == rank:
        raise ValueError("There are too few samples for this many batches and protected covariates.")
    if ref is not None:
        design[:, ref] = 1
    coef = (np.linalg.lstsq(design, y, rcond=None)[0] if penalty is None else
            _ridge(design, y, penalty, slice(k) if ref is None else [ref], range(k, k + len(names) - len(levels))))
    grand = np.average(coef[:k], axis=0, weights=n) if ref is None else coef[ref]
    rows = slice(None) if ref is None else code == ref
    sd = np.sqrt(np.mean((y-design@coef)[rows]**2, axis=0))
    keep = sd > 1e-12 * abs(y).max(axis=0)
    if penalty is None:
        keep &= np.logical_and.reduce([np.ptp(y[code==i], axis=0)>0 for i in range(k) if n[i]>1])
    if keep.sum()<2:
        raise ValueError("Too few variable features for empirical Bayes priors.")
    sd[~keep] = 1
    z = (y-grand-cov@coef[k:])/sd
    gamma, delta = np.zeros((k, y.shape[1])), np.ones((k, y.shape[1]))
    gamma[:, keep], delta[:, keep] = _empirical_bayes(z[:, keep], code, mean_only, parametric, ref)
    return dict(grand=grand, coef=coef[k:], sd=sd, delta=delta, gamma=gamma, names=names, levels=levels, reference=ref)


def _ridge(design, y, penalty, level, numeric):
    """Ridge coefficients, after reComBat (BSD-3-Clause, copyright 2021 Machine Learning and Computational Biology Lab).

    level: columns that carry the overall level of a feature. numeric: columns with numeric covariates.
    """
    if penalty < 0:
        raise ValueError("The penalty cannot be negative.")
    # The original penalises the level of a feature too. When covariates overlap with batch, that moves part of the
    # level into the covariates: many units on log2 data. So centre the features, and standardise numeric covariates
    # to be free of their units. The result equals the original on data prepared in this way.
    x, numeric, average = design.copy(), list(numeric), y.mean(axis=0)
    centre, scale = x[:, numeric].mean(axis=0), x[:, numeric].std(axis=0)
    scale[scale == 0] = 1
    x[:, numeric] = (x[:, numeric] - centre) / scale
    u, d, vt = np.linalg.svd(x, full_matrices=False)
    d = np.divide(d, d ** 2 + penalty, out=np.zeros_like(d), where=d > 1e-10 * d[0])
    coef = vt.T @ (d[:, None] * (u.T @ (y - average)))
    coef[numeric] /= scale[:, None]
    coef[level] += average - centre @ coef[numeric]
    return coef


def fit_correction(matrix, obs, method="additive", *, protected=(), **settings):
    """Fit on a finite analysis-scale calibration matrix; obs is sample-indexed.

    settings, for "combat" only:
    reference_batch: adjust the other batches to this one, which stays as it is.
    mean_only: correct shifts but not spread, which also works for batches with one sample. As in sva, more of
    each shift stays in the data than without this setting.
    parametric: False uses nonparametric priors. They follow shifts of any distribution, but do badly for a
    feature whose shift is unlike that of all others.
    penalty: ridge penalty for covariates that overlap with each other or with batch, as in 'recombat'.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}.")
    if settings and method != "combat":
        raise TypeError(f"'{method}' has no settings.")
    y = _matrix(matrix)
    required = ["batch"]
    if method in ("additive", "combat"):
        required.extend(protected)
    if method in ("reference", "qc_drift"):
        required.append("reference")
    if method == "qc_drift":
        required.append("order")
    if set(required) - set(obs):
        raise ValueError("Missing calibration metadata: " + str(set(required)-set(obs)))
    obs = _align(obs[required], matrix.index)
    batches = pd.Index(obs.batch.unique())
    s = {}
    if method == "additive":
        s["offset"] = fit_batch(matrix, obs.batch, obs[list(protected)] if protected else None).offsets.loc[batches].to_numpy()
    elif method in ("reference", "qc_drift"):
        if not pd.api.types.is_bool_dtype(obs.reference):
            raise ValueError("reference must be a Boolean common-material indicator.")
        ref = matrix.loc[obs.reference]
        means = ref.groupby(obs.batch, observed=True).mean().reindex(batches)
        if means.isna().any().any():
            raise ValueError("Common reference required in every batch.")
        s["offset"] = (means - means.mean()).to_numpy()
        if method == "qc_drift":
            s.update(curves={}, target=means.mean().to_numpy())
            for b in batches:
                sub = ref.loc[obs.batch[ref.index].eq(b)]
                curve = sub.groupby(obs.order.loc[sub.index], sort=True).mean()
                grid = curve.index.to_numpy(float)
                if len(grid) < 4 or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0):
                    raise ValueError("Need four distinct numeric QC run orders per batch.")
                smooth = []
                for t in grid:
                    distance = abs(grid-t)
                    radius = np.partition(distance, max(3, len(grid)//2))[max(3, len(grid)//2)]
                    w = np.maximum(0, 1-(distance/radius)**3)**3
                    design = np.column_stack((np.ones(len(grid)), grid-t))
                    smooth.append(np.linalg.lstsq(design*np.sqrt(w[:, None]),
                                  curve.to_numpy()*np.sqrt(w[:, None]), rcond=None)[0][0])
                s["curves"][b] = (grid, np.asarray(smooth))
    elif method == "combat":
        s = _fit_combat(y, obs, batches, tuple(protected), **settings)
    return Correction(method, matrix.columns.copy(), batches, s)

