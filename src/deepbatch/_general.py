"""Corrections for any data type."""
import numpy as np

from ._table import CORRECT_METHODS
from .correction import fit_correction
from .model import fit_batch


def _center(x, codes, how):
    out = x.copy()
    stat = np.mean if how == "mean" else np.median
    target = stat(x, axis=0)
    for i in np.unique(codes):
        out[codes == i] += target - stat(x[codes == i], axis=0)
    return out


def _zscore(x, codes):
    out = x.copy()
    grand = x.mean(0)
    n = np.bincount(codes)
    if n.min() < 2:
        raise ValueError("Scaling needs at least two samples per batch.")
    var = np.stack([x[codes == i].var(0, ddof=1) for i in range(len(n))])
    pooled = np.sqrt(((n - 1)[:, None] * var).sum(0) / (n - 1).sum())
    for i in range(len(n)):
        sd = np.sqrt(var[i])
        ratio = np.divide(pooled, sd, out=np.ones_like(sd), where=sd > 0)
        out[codes == i] = (x[codes == i] - x[codes == i].mean(0)) * ratio + grand
    return out


def _quantile(x):
    """Quantile-normalise samples to the mean distribution, averaging ties."""
    target = np.sort(x, axis=1).mean(0)
    out = np.empty_like(x)
    for i, row in enumerate(x):
        order = np.argsort(row, kind="stable")
        _, inverse, count = np.unique(row, return_inverse=True, return_counts=True)
        sums = np.bincount(inverse[order], target)
        out[i] = (sums / count)[inverse]
    return out


@CORRECT_METHODS.add("none", "No correction")
def _run_none(s):
    return s.x.copy()


@CORRECT_METHODS.add("limma", "Linear-model batch offsets with protected covariates (limma removeBatchEffect)")
def _run_limma(s):
    return fit_batch(s.data, s.batch, s.cov).correct(s.data, s.batch).to_numpy()


def _fitted(s, name, protected=(), settings=None, **columns):
    """Fit on all samples and apply to the same samples."""
    meta = s.obs[list(protected)].assign(batch=s.batch, **columns)
    fit = fit_correction(s.data, meta, name, protected=protected, **(settings or {}))
    return fit.transform(s.data, meta).to_numpy()


@CORRECT_METHODS.add("combat", "Empirical Bayes location and scale (ComBat)")
def _run_combat(s, reference_batch=None, mean_only=False, parametric=True):
    """The settings are explained in fit_correction."""
    out = _fitted(s, "combat", s.protected, dict(reference_batch=reference_batch, mean_only=mean_only,
                                                 parametric=parametric))
    same = abs(out - s.x).max(axis=0) <= 1e-12 * abs(s.x).max(axis=0)  # Up to rounding.
    left = (same & (np.ptp(s.x, axis=0) > 0)).sum()
    if left:
        s.notes.append(f"ComBat left {left} of {s.x.shape[1]} features as they were, because each has the same value in "
                       "all samples of some batch, and their batch effect stays. Leave out features that are rarely "
                       "detected, or use 'limma', which corrects them too.")
    return out


@CORRECT_METHODS.add("ratio", "Offsets from a shared reference material in every batch")
def _run_ratio(s):
    s.notes.append("The offsets come from the reference samples, so their agreement looks better than it is.")
    return _fitted(s, "reference", reference=s.references("ratio"))


def _ignores_biology(s, method):
    if s.design.status == "confounded":
        raise ValueError(f"'{method}' would remove the biology here: batch and protected covariates are confounded.")
    if s.design.status != "balanced":
        s.notes.append(f"'{method}' ignores the protected covariates and will remove real biology in this design.")


@CORRECT_METHODS.add("center_mean", "Per-batch mean centring")
def _run_center_mean(s):
    _ignores_biology(s, "center_mean")
    return _center(s.x, s.codes, "mean")


@CORRECT_METHODS.add("center_median", "Per-batch median centring")
def _run_center_median(s):
    _ignores_biology(s, "center_median")
    return _center(s.x, s.codes, "median")


@CORRECT_METHODS.add("zscore", "Per-batch mean and variance alignment")
def _run_zscore(s):
    _ignores_biology(s, "zscore")
    return _zscore(s.x, s.codes)


@CORRECT_METHODS.add("quantile", "Quantile normalisation across samples")
def _run_quantile(s):
    s.notes.append("Quantile normalisation aligns whole samples and may leave feature-level batch effects.")
    return _quantile(s.x)
