"""Test a group difference while allowing for batches, without correcting the data first."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import t as student

from ._shrinkage import _moderate
from .design import check_design
from .detection import bh
from .model import _dummies, _labels, _matrix


def _whitened(z, codes, sizes, ratio):
    """Rows of z made independent, if batches vary `ratio` times as much as the noise."""
    means = np.zeros((len(sizes), z.shape[1]))
    np.add.at(means, codes, z)
    means /= sizes[:, None]
    return z - ((1 - 1 / np.sqrt(1 + ratio * sizes))[:, None] * means)[codes]


def _batch_ratio(y, x, codes, sizes):
    """Variance between batches over the noise variance, shared by all features (REML)."""
    df = len(y) - x.shape[1]

    def loss(ratio):
        q, r = np.linalg.qr(_whitened(x, codes, sizes, ratio))
        w = _whitened(y, codes, sizes, ratio)
        rest = (w ** 2).sum(axis=0) - ((q.T @ w) ** 2).sum(axis=0)
        fixed = np.log1p(ratio * sizes).sum() + 2 * np.log(np.abs(np.diag(r))).sum()
        return y.shape[1] * fixed + df * np.log(np.maximum(rest, np.finfo(float).tiny)).sum()
    best = minimize_scalar(lambda v: loss(np.exp(v)), bounds=(-7, 10), method="bounded")
    return float(np.exp(best.x)) if best.fun < loss(0) else 0.0


def test_groups(data, obs, group="group", *, contrast=None, batch="batch", protected=()):
    """Test every feature for a difference between two groups, or a trend with a number.

    Works on the *uncorrected* analysis-scale values. Tests on corrected values forget that the batch effect was
    estimated, and find differences that do not exist. Here the batches are part of the model, as random effects whose
    size relative to the noise is shared by all features. Compared with batches as fixed effects, this keeps what the
    differences between batches say about the groups when some batches hold few samples of one group. Noise variances
    are steadied across features. Both ideas come from limma (Smyth 2004; Smyth, Michaud and Scott 2005).

    group: a column of obs. contrast: (group, baseline), needed if there are more than two groups. With two, the
    baseline is the first in alphabetical order. protected: other columns to allow for, such as age or sex.
    Returns a table with estimate, standard_error, t, df, p_value and bh_q; its attrs hold the contrast and batch_ratio.
    """
    protected = [protected] if isinstance(protected, str) else list(protected)
    missing = {group, batch, *protected} - set(obs)
    if missing:
        raise ValueError(f"Columns not found in obs: {', '.join(sorted(missing))}.")
    y, label, obs = _matrix(data), _labels(obs[batch], data.index), obs.loc[data.index]
    if obs[[group, *protected]].isna().any().any():
        raise ValueError("Some samples have no group or covariate. Leave them out first.")
    if label.nunique() > 1 and check_design(label, obs[[group, *protected]]).status == "confounded":
        raise ValueError("The groups or covariates and the batches are fully confounded. No test can say whether a "
                         "difference comes from biology or from the batch.")
    numeric = pd.api.types.is_numeric_dtype(obs[group]) and not pd.api.types.is_bool_dtype(obs[group])
    if numeric and contrast is None:
        effect, name = obs[[group]].to_numpy(float), f"{group}, per unit"
    else:
        kind = obs[group].astype(str)
        levels = sorted(kind.unique())
        if contrast is None and len(levels) == 2:
            contrast = levels[::-1]
        if contrast is None or len(contrast) != 2 or not {str(v) for v in contrast} <= set(levels):
            raise ValueError(f"Set contrast=(group, baseline) to two of: {', '.join(levels)}.")
        first, base = map(str, contrast)
        order = [first, *(v for v in levels if v not in (first, base))]
        effect, name = (kind.to_numpy()[:, None] == np.array(order)).astype(float), f"{first} - {base}"
    others = _dummies(obs[protected]).to_numpy(float) if protected else np.empty((len(y), 0))
    x = np.column_stack((effect, np.ones(len(y)), others))
    codes, names = pd.factorize(label)
    df = len(y) - x.shape[1]
    if np.linalg.matrix_rank(x) < x.shape[1] or df < 1:
        raise ValueError("There are too few samples, or some covariates repeat each other or the group.")
    sizes = np.bincount(codes)
    y = y - y.mean(axis=0)
    ok = y.var(axis=0) > np.finfo(float).eps * np.maximum(1, data.to_numpy(float).mean(axis=0) ** 2)
    ratio = _batch_ratio(y[:, ok], x, codes, sizes) if ok.any() and len(names) > 1 else 0.0
    q, r = np.linalg.qr(_whitened(x, codes, sizes, ratio))
    w, inverse = _whitened(y, codes, sizes, ratio), np.linalg.inv(r)
    scores = q.T @ w
    noise = np.maximum((w ** 2).sum(axis=0) - (scores ** 2).sum(axis=0), 0) / df
    ok &= noise > np.finfo(float).eps * y.var(axis=0)
    out = pd.DataFrame({"estimate": inverse[0] @ scores}, index=data.columns)
    out["standard_error"], out["t"], out["df"], out["p_value"] = np.nan, np.nan, np.nan, np.nan
    if ok.any():
        steady, added = _moderate(noise[ok], df)
        out.loc[ok, "standard_error"] = np.sqrt(steady * (inverse[0] ** 2).sum())
        out["t"] = out.estimate / out.standard_error
        out.loc[ok, "df"] = min(df + added, 1e6)
        out["p_value"] = 2 * student.sf(out.t.abs(), out.df)
    out["bh_q"] = bh(out.p_value.to_numpy())
    out.attrs = {"contrast": name, "batch_ratio": round(ratio, 4)}
    return out


test_groups.__test__ = False  # pytest would take it for a test.
