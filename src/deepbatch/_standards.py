"""Normalisation with internal standards. Values are on a log2 scale, and the standards themselves stay as measured."""
import numpy as np
import pandas as pd

from ._table import CORRECT_METHODS


def _split(s, method, standards, least=1):
    """Columns of the standards and of all other features."""
    if standards is None or not len(standards):
        raise ValueError(f"'{method}' needs `standards`: the names of the internal standards.")
    standards = [standards] if isinstance(standards, str) else standards
    found = s.data.columns.get_indexer(pd.Index(standards).unique())
    if (found < 0).any():
        raise ValueError("Some internal standards are not in the data.")
    if len(found) < least:
        raise ValueError(f"'{method}' needs at least {least} internal standards.")
    rest = np.setdiff1d(np.arange(s.x.shape[1]), found)
    if not len(rest):
        raise ValueError("All features are internal standards, so nothing is left to correct.")
    s.notes.append("The internal standards themselves are unchanged. Batch labels were not used.")
    return found, rest


def _explained(x, y):
    """Part of the centred columns of y that a linear combination of the centred columns of x explains."""
    return x @ np.linalg.lstsq(x, y, rcond=None)[0]


@CORRECT_METHODS.add("standard_mean", "Subtract the mean of the internal standards")
def _run_standard_mean(s, standards=None):
    found, rest = _split(s, "standard_mean", standards)
    level = s.x[:, found].mean(axis=1)
    y = s.x.copy()
    y[:, rest] -= (level - level.mean())[:, None]
    return y


@CORRECT_METHODS.add("nomis", "Best combination of all internal standards for each feature (NOMIS)")
def _run_nomis(s, standards=None):
    found, rest = _split(s, "nomis", standards)
    if len(s.x) < len(found) + 3:
        raise ValueError("'nomis' needs at least three more samples than internal standards.")
    y, z = s.x.copy(), s.x[:, found]
    y[:, rest] -= _explained(z - z.mean(axis=0), y[:, rest] - y[:, rest].mean(axis=0))
    return y


@CORRECT_METHODS.add("ccmn", "Internal standards without the biology that leaks into them (CCMN)")
def _run_ccmn(s, standards=None, components=1):
    found, rest = _split(s, "ccmn", standards, 2)
    model = s.biology("ccmn", "variation of the standards")
    y, z = s.x.copy(), s.x[:, found]
    spread = z.std(axis=0, ddof=1)
    if (spread == 0).any():
        raise ValueError("An internal standard has the same value in all samples. Remove it from `standards`.")
    z = (z - z.mean(axis=0)) / spread
    z = z - model @ np.linalg.lstsq(model, z, rcond=None)[0]
    most = min(len(s.x) - np.linalg.matrix_rank(model) - 1, np.linalg.matrix_rank(z, tol=1e-8 * np.sqrt(z.size)))
    if components != int(components) or not 1 <= components <= most:
        raise ValueError(f"components must be a whole number between 1 and {most} for this study.")
    u, d, _ = np.linalg.svd(z, full_matrices=False)
    y[:, rest] -= _explained(u[:, :components] * d[:components], y[:, rest] - y[:, rest].mean(axis=0))
    return y


@CORRECT_METHODS.add("bmis", "Best-matched internal standard for each feature (B-MIS)")
def _run_bmis(s, standards=None, min_gain=0.4, min_rsd=0.1):
    found, rest = _split(s, "bmis", standards)
    qc = s.references("bmis")
    if qc.sum() < 3:
        raise ValueError("'bmis' needs at least three pooled QC samples, marked in the reference column.")
    y, z = s.x.copy(), s.x[:, found]

    def rsd(v):
        v = 2 ** (v - v.mean(axis=0))
        return v.std(axis=0, ddof=1) / v.mean(axis=0)

    before = rsd(y[qc][:, rest])
    after = np.array([rsd(y[qc][:, rest] - z[qc, j][:, None]) for j in range(len(found))])
    best = after.argmin(axis=0)
    good = (before > min_rsd) & (before - after.min(axis=0) > min_gain * before)
    y[:, rest[good]] -= (z - np.log2((2 ** z).mean(axis=0)))[:, best[good]]
    s.notes.append(f"{good.sum()} of {len(rest)} features were matched to a standard. The others keep their values.")
    return y
