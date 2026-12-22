"""Batch shifts and spread, shrunk towards no change (experimental)."""
import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma

from ._table import CORRECT_METHODS
from .model import _labels, _matrix, fit_batch


def shrunken_offsets(data, batch, protected=None):
    """Batch offsets shrunk towards zero, feature by feature (experimental).

    The spread of true shifts, tau2, is estimated for each batch contrast by the
    method of moments. Each offset is multiplied by tau2 / (tau2 + error
    variance), so data with no batch effect are left almost unchanged.
    """
    fit = fit_batch(data, batch, protected)
    offsets = fit.offsets.to_numpy()
    k = len(offsets)
    codes = fit.offsets.index.get_indexer(_labels(batch, data.index))
    weights = np.bincount(codes) / len(codes)
    cov = np.zeros((k, k))
    cov[1:, 1:] = fit._batch_cov
    centre = np.eye(k) - np.outer(np.ones(k), weights)
    unit = np.diag(centre @ cov @ centre.T)[:, None]
    error = unit * fit._noise
    tau2 = np.maximum(0, (offsets ** 2 - error).mean(1, keepdims=True))
    factor = np.divide(tau2, tau2 + error, out=np.zeros_like(error), where=(tau2 + error) > 0)
    return pd.DataFrame(offsets * factor, index=fit.offsets.index, columns=data.columns), factor


def _shrink(data, batch, protected=None, new=None):
    """Remove shrunken batch offsets, then align spread where batches clearly differ in it.

    The residuals of batch b and feature f are divided by exp(v / 2), where v is
    the log variance ratio to the pooled variance. v is shrunk towards the batch
    average by the method of moments, and a batch average or a spread between
    features within three standard errors of zero is treated as zero.
    new: optional (data, batch, protected) to correct with values estimated on `data`.
    """
    offsets, _ = shrunken_offsets(data, batch, protected)
    target, target_batch, target_cov = new or (data, batch, protected)
    n, levels = len(data), offsets.index

    def design(cov):
        return np.ones((len(cov), 1)) if protected is None else np.column_stack((np.ones(len(cov)), cov))
    if protected is None:
        base, base_new = design(data), design(target)
    else:
        both = pd.get_dummies(pd.concat([protected, target_cov], ignore_index=True), drop_first=True, dtype=float)
        base, base_new = design(both.to_numpy()[:n]), design(both.to_numpy()[n:])
    codes, codes_new = (levels.get_indexer(_labels(v, d.index)) for v, d in ((batch, data), (target_batch, target)))
    x, x_new = (np.column_stack((b, (c[:, None] == np.arange(1, len(levels))).astype(float)))
                for b, c in ((base, codes), (base_new, codes_new)))
    y, y_new = _matrix(data), _matrix(target)
    q, r = np.linalg.qr(x)
    coef = np.linalg.solve(r, q.T @ y)
    resid, resid_new = y - x @ coef, y_new - x_new @ coef
    leverage = (q ** 2).sum(1)
    noise = (resid ** 2).sum(0) / (n - x.shape[1])
    ok = noise > np.finfo(float).eps * np.maximum(1, y.var(0))
    out = y_new - offsets.to_numpy()[codes_new]
    features = ok.sum()
    for k in range(len(levels)):
        i, j = codes == k, codes_new == k
        df = (1 - leverage[i]).sum()
        if df < 3 or features < 2:
            continue
        v = np.log(np.maximum((resid[i][:, ok] ** 2).sum(0) / df / noise[ok], 1e-6)) - (digamma(df / 2) - np.log(df / 2))
        error, mean, spread = polygamma(1, df / 2), v.mean(), v.var()
        tau2 = max(0, spread - error)
        if abs(mean) <= 3 * np.sqrt(spread / features):
            mean = 0
        if tau2 <= 3 * (tau2 + error) * np.sqrt(2 / features):
            tau2 = 0
        v = mean + tau2 / (tau2 + error) * (v - v.mean())
        out[np.ix_(j, ok)] += resid_new[np.ix_(j, ok)] * np.expm1(-v / 2)
    return pd.DataFrame(out, index=target.index, columns=data.columns)


def worth_correcting(data, batch, protected=None):
    """Whether subtracting estimated batch offsets should reduce error.

    Subtraction trades the true shift for the error of its estimate. The mean
    squared true shift is estimated by offset^2 - error variance, so correcting
    pays off only when offset^2 exceeds twice the error variance on average.
    """
    fit = fit_batch(data, batch, protected)
    offsets = fit.offsets.to_numpy()
    codes = fit.offsets.index.get_indexer(_labels(batch, data.index))
    weights = np.bincount(codes) / len(codes)
    k = len(offsets)
    cov = np.zeros((k, k))
    cov[1:, 1:] = fit._batch_cov
    centre = np.eye(k) - np.outer(np.ones(k), weights)
    error = np.diag(centre @ cov @ centre.T) * fit._noise.mean()
    return bool(weights @ (offsets ** 2).mean(1) > 2 * (weights @ error))


@CORRECT_METHODS.add("shrink", "Experimental: batch shifts and spread, shrunk towards no change")
def _run_shrink(s):
    return _shrink(s.data, s.batch, s.cov).to_numpy()
