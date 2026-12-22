"""Relatives of ComBat: for covariates that overlap, and for repeated samples of the same subjects."""
import numpy as np
import pandas as pd

from ._general import _fitted
from ._table import CORRECT_METHODS
from .correction import _covariates, _empirical_bayes, _levels


@CORRECT_METHODS.add("recombat", "ComBat for covariates that overlap with each other or with batch (reComBat)")
def _run_recombat(s, penalty=1e-9, reference_batch=None, mean_only=False, parametric=True):
    if s.design.status == "confounded":
        s.notes.append("In this design the split between batch and biology rests on the penalty of 'recombat', not on "
                       "the data. Do not draw conclusions about the protected covariates from the corrected values.")
    return _fitted(s, "combat", s.protected, dict(reference_batch=reference_batch, mean_only=mean_only,
                                                  parametric=parametric, penalty=penalty))


def _random_intercept(y, x, subject):
    """REML fit of y = x @ coef + a random intercept per subject, for all features at once.

    Returns the coefficients, the predicted intercept of every sample and the residual standard deviations.
    """
    z = (subject[:, None] == np.arange(subject.max() + 1)).astype(float)
    q = np.linalg.qr(x)[0]
    # Without the part that x explains, subjects differ only along the columns of u. The variance along them is
    # 1 + d ** 2 * ratio, in units of the residual variance; ratio is the variance between subjects in these units.
    u, d, vt = np.linalg.svd(z - q @ (q.T @ z), full_matrices=False)
    r, df = int((d > 1e-8).sum()), len(y) - x.shape[1]
    if not 0 < r < df:
        raise ValueError("'longcombat' needs more repeated samples to tell subjects, batches and noise apart in this "
                         "design.")
    u, d, vt = u[:, :r], d[:r, None], vt[:r]
    along = u.T @ y
    square = along ** 2
    rest = np.maximum(((y - q @ (q.T @ y)) ** 2).sum(axis=0) - square.sum(axis=0), 0)

    def slope(ratio):
        """Derivative of the REML deviance."""
        v = 1 + d ** 2 * ratio
        total = rest + (square / v).sum(axis=0)
        return (d ** 2 / v).sum(axis=0) - df * (d ** 2 * square / v ** 2).sum(axis=0) / total

    grid = np.append(0, np.logspace(-4, 8, 73))
    with np.errstate(divide="ignore", invalid="ignore"):  # Features without any spread.
        deviance = [np.log(v).sum() + df * np.log(rest + 1 / v @ square) for v in 1 + d.T ** 2 * grid[:, None]]
        best = np.argmin(deviance, axis=0)
        low, high = grid[np.maximum(best - 1, 0)], grid[np.minimum(best + 1, len(grid) - 1)]
        for _ in range(50):
            ratio = (low + high) / 2
            rising = slope(ratio) > 0
            low, high = np.where(rising, low, ratio), np.where(rising, ratio, high)
    v = 1 + d ** 2 * ratio
    intercept = (vt.T @ (d * ratio / v * along))[subject]
    sd = np.sqrt((rest + (square / v).sum(axis=0)) / df)
    return np.linalg.lstsq(x, y - intercept, rcond=None)[0], intercept, sd


@CORRECT_METHODS.add("longcombat", "ComBat for repeated samples of the same subjects (longitudinal ComBat)")
def _run_longcombat(s, subject="subject"):
    """After the longCombat R package by Joanne Beer (MIT in its DESCRIPTION, Artistic-2.0 in its licence file)."""
    if subject not in s.obs or s.obs[subject].isna().any():
        raise ValueError("'longcombat' needs a complete column that names the subject of every sample. Set `subject` "
                         "to the name of that column.")
    if subject in s.protected:
        raise ValueError(f"Leave '{subject}' out of `protected`: 'longcombat' keeps subjects apart by itself.")
    who, n = pd.factorize(s.obs[subject])[0], np.bincount(s.codes)
    if who.max() + 1 == len(who):
        raise ValueError("'longcombat' needs subjects with more than one sample. Without them, use 'combat'.")
    if min(n) < 2:
        raise ValueError("'longcombat' needs at least two samples in every batch.")
    cov = _covariates(s.obs, s.protected, _levels(s.obs, s.protected))
    x = np.column_stack((np.eye(len(n))[s.codes], cov))
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("In this design 'longcombat' cannot tell batch and the protected covariates apart, or some "
                         "covariates repeat each other.")
    coef, intercept, sd = _random_intercept(s.x, x, who)
    expected = np.average(coef[:len(n)], axis=0, weights=n) + cov @ coef[len(n):] + intercept
    keep = sd > 1e-12 * abs(s.x).max(axis=0)
    if keep.sum() < 2:
        raise ValueError("Too few variable features for empirical Bayes priors.")
    z = (s.x - expected)[:, keep] / sd[keep]
    gamma, delta = _empirical_bayes(z, s.codes)
    out = s.x.copy()
    out[:, keep] = (z - gamma[s.codes]) / np.sqrt(delta[s.codes]) * sd[keep] + expected[:, keep]
    return out
