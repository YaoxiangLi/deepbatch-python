"""Batch shifts and spread, shrunk towards no change. The default correction.

Every feature is judged against its own noise. A few noisy features would otherwise hide the batch effect of all others.
The idea is not new: shifts are shrunk with a mixture prior learned from all features, as in ashr (Stephens 2017,
doi 10.1093/biostatistics/kxw041), and noise variances are moderated as in limma (Smyth 2004, doi 10.2202/1544-6115.1027).
Here both are applied to batch shifts, with a test before and the spread after. The code is our own.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma
from scipy.stats import chi2

from ._table import CORRECT_METHODS
from .model import _dummies, _labels, _matrix, fit_batch

DOUBT = 10  # How many extra features without a batch effect the prior starts with, as in ashr.
ALPHA = 0.05  # Shifts are corrected only if a test of any batch effect falls below this.
ENOUGH = 50000  # Shifts from which the prior is learned. Wide data give an even sample of features.


def _inverse_trigamma(y):
    x = 0.5 + 1 / y
    for _ in range(50):
        value = polygamma(1, x)
        step = value * (1 - value / y) / polygamma(2, x)
        x += step
        if abs(step / x) < 1e-8:
            break
    return x


def _log_bias(df):
    """Expected log of a variance estimated with df degrees of freedom, over its true value."""
    return digamma(df / 2) - np.log(df / 2)


def _moderate(noise, df):
    """Noise variances pulled towards their average, as in limma (Smyth 2004), and the added df."""
    if len(noise) < 2:
        return noise, 0.0
    e = np.log(noise) - _log_bias(df)
    extra = e.var(ddof=1) - polygamma(1, df / 2)
    if extra <= 0:
        return np.full_like(noise, np.exp(e.mean())), np.inf
    prior = 2 * _inverse_trigamma(extra)
    return (prior * np.exp(e.mean() + _log_bias(prior)) + df * noise) / (prior + df), prior


def _independent(resid, df):
    """Number of independent features whose average would vary as much as that of these correlated ones."""
    f = resid.shape[1]
    gram = resid @ resid.T if len(resid) < f else resid.T @ resid
    total = ((gram / df) ** 2).sum() * df / (df + 1) - f ** 2 / df
    return f ** 2 / max(f, total) if df > 1 else f


def _posterior(shifts, error, rounds=60):
    """Expected true shifts, given the estimated ones in units of noise (batches by features).

    The prior is a mixture: no shift, or a shift of one of twelve sizes, around zero or around the average of the batch.
    All batches share the weights, which are estimated from the data.
    """
    sizes = np.geomspace(error.min() / 4, max(4 * (shifts ** 2).max(), error.max()), 12)
    sizes = np.concatenate(([0], sizes, sizes))
    centre = np.where(np.arange(25) < 13, 0, shifts.mean(axis=1)[:, None])
    total = sizes + error[:, None]

    def likelihood(x, c, t):
        fit = -0.5 * np.log(t) - (x[..., None] - c) ** 2 / (2 * t)
        return np.exp(fit - fit.max(axis=-1, keepdims=True))

    some = likelihood(shifts[:, ::-(-shifts.size // ENOUGH)], centre[:, None], total[:, None])
    weight = np.full(25, 1 / 25)
    for _ in range(rounds - 1):
        share = some * weight
        share /= share.sum(axis=2, keepdims=True)
        weight = share.sum(axis=(0, 1))
        weight[0] += DOUBT
        weight /= weight.sum()
    out = np.empty_like(shifts)
    for i, (x, c, t) in enumerate(zip(shifts, centre, total)):
        share = likelihood(x, c, t) * weight
        out[i] = (share * (c + sizes / t * (x[:, None] - c))).sum(axis=1) / share.sum(axis=1)
    return out


@dataclass
class _Fit:
    levels: pd.Index
    codes: np.ndarray
    coef: np.ndarray
    resid: np.ndarray
    leverage: np.ndarray
    df: int
    noise: np.ndarray
    ok: np.ndarray  # Features that vary.
    raw: np.ndarray  # Estimated shift of every batch and feature.
    shifts: np.ndarray  # The same, shrunk.


def _design(cov, codes, k):
    return np.column_stack((np.ones(len(codes)), cov, codes[:, None] == np.arange(1, k))).astype(float)


def _fit(data, batch, cov):
    """cov: matrix of the protected covariates."""
    y, levels = _matrix(data), pd.Index(pd.unique(batch))
    codes, k = levels.get_indexer(batch), len(levels)
    x = _design(cov, codes, k)
    q, r = np.linalg.qr(x)
    first, df = x.shape[1] - k + 1, len(y) - x.shape[1]
    scores = q.T @ y
    coef = np.linalg.solve(r, scores)
    resid = y - x @ coef
    noise = (resid ** 2).sum(axis=0) / df
    ok = noise > np.finfo(float).eps * np.maximum(1, y.var(axis=0))
    centre = np.eye(k) - np.bincount(codes) / len(y)
    raw = centre @ np.vstack((np.zeros(y.shape[1]), coef[first:]))
    shifts = np.zeros_like(raw)
    if ok.any():
        sd = np.sqrt(_moderate(noise[ok], df)[0])
        rows = np.vstack((np.zeros(len(r)), np.linalg.inv(r)[first:]))
        error = ((centre @ rows) ** 2).sum(axis=1)
        features = _independent(resid[:, ok] / np.sqrt(noise[ok]), df)
        strength = ((scores[first:, ok] / sd) ** 2).mean()
        if chi2.sf(strength * features * (k - 1), features * (k - 1)) <= ALPHA:
            shifts[:, ok] = _posterior(raw[:, ok] / sd, error) * sd
    return _Fit(levels, codes, coef, resid, (q ** 2).sum(axis=1), df, noise, ok, raw, shifts)


def _spread(fit, k):
    """Log variance ratio of batch k to all batches for every varying feature, shrunk towards their average.

    An average, or a spread between features, within three standard errors of zero is treated as zero.
    """
    rows, features = fit.codes == k, fit.ok.sum()
    df = (1 - fit.leverage[rows]).sum()
    if df < 5 or features < 2:
        return 0
    v = (fit.resid[rows][:, fit.ok] ** 2).sum(axis=0) / df / fit.noise[fit.ok]
    v = np.log(np.maximum(v, 1e-6)) - _log_bias(df)
    error, mean, spread = polygamma(1, df / 2), v.mean(), v.var()
    true = max(0, spread - error)
    if true <= 3 * (true + error) * np.sqrt(2 / features):
        true = 0
    return mean * (abs(mean) > 3 * np.sqrt(spread / features)) + true / (true + error) * (v - mean)


def _shrink(data, batch, protected=None, new=None):
    """Remove shrunken batch shifts, then align the spread where batches clearly differ in it.

    new: optional (data, batch, protected) to correct with values estimated on `data`.
    """
    target, target_batch, target_cov = new or (data, batch, protected)
    batch, target_batch = _labels(batch, data.index), _labels(target_batch, target.index)
    cov = pd.DataFrame(index=range(len(data) + len(target))) if protected is None else _dummies(
        pd.concat([protected.loc[data.index], target_cov.loc[target.index]], ignore_index=True))
    cov = cov.to_numpy(float)
    fit_batch(data, batch, protected)  # Stops with a reason where batch and biology cannot be told apart.
    fit = _fit(data, batch, cov[:len(data)])
    codes, y = fit.levels.get_indexer(target_batch), _matrix(target)
    if (codes < 0).any():
        raise ValueError("No calibration for one or more batches.")
    resid = y - _design(cov[len(data):], codes, len(fit.levels)) @ fit.coef
    out = y - fit.shifts[codes]
    for k in range(len(fit.levels)):
        rows = np.ix_(codes == k, fit.ok)
        out[rows] += resid[rows] * np.expm1(-_spread(fit, k) / 2)
    return pd.DataFrame(out, index=target.index, columns=data.columns)


def shrunken_offsets(data, batch, protected=None):
    """Batch offsets shrunk towards zero, feature by feature.

    Offsets are compared with the noise of their own feature. How many features have a batch effect, and how large it
    is, is learned from all features. Without a sign of any batch effect, all offsets are zero. Returns the offsets and
    their ratio to the estimated ones, above 1 where an offset is pulled up to the average of its batch.
    """
    fit_batch(data, batch, protected)
    batch = _labels(batch, data.index)
    cov = np.empty((len(data), 0)) if protected is None else _dummies(protected.loc[data.index]).to_numpy(float)
    fit = _fit(data, batch, cov)
    kept = np.divide(fit.shifts, fit.raw, out=np.zeros_like(fit.raw), where=fit.raw != 0)
    return pd.DataFrame(fit.shifts, index=fit.levels, columns=data.columns), kept


def worth_correcting(data, batch, protected=None):
    """Whether subtracting estimated batch offsets should reduce error.

    Subtraction trades the true shift for the error of its estimate. In units of the noise of each feature, the mean
    squared true shift is estimated by offset^2 - error, so correcting pays off when offset^2 exceeds twice the error.
    """
    fit = fit_batch(data, batch, protected)
    ok = fit._noise > np.finfo(float).eps * np.maximum(1, data.var(ddof=0).to_numpy())
    if not ok.any():
        return True
    shifts = fit.offsets.to_numpy()[:, ok] / np.sqrt(_moderate(fit._noise[ok], fit.residual_df)[0])
    weights = np.bincount(fit.offsets.index.get_indexer(_labels(batch, data.index))) / len(data)
    k = len(weights)
    cov = np.zeros((k, k))
    cov[1:, 1:] = fit._batch_cov
    centre = np.eye(k) - weights
    return bool(weights @ (shifts ** 2).mean(axis=1) > 2 * weights @ np.diag(centre @ cov @ centre.T))


@CORRECT_METHODS.add("shrink", "Batch shifts and spread, shrunk towards no change")
def _run_shrink(s):
    return _shrink(s.data, s.batch, s.cov).to_numpy()
