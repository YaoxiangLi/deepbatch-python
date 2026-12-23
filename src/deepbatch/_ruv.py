"""Removal of unwanted variation learned from technical replicates and negative controls (the RUV family)."""
import numpy as np
import pandas as pd

from ._table import CORRECT_METHODS, COUNT_METHODS
from .model import _own_sets


def _find_controls(s, method, controls):
    """Column numbers of the control features."""
    if controls is None or not len(controls):
        raise ValueError(f"'{method}' needs `controls`: features that should not differ between biological groups.")
    controls = [controls] if isinstance(controls, str) else controls
    found = s.data.columns.get_indexer(pd.Index(controls).unique())
    if (found < 0).any():
        raise ValueError("Some control features are not in the data.")
    return found


def _replicate_sets(s, method, replicates):
    """Number of the replicate set of each sample. A sample without a value is a set of its own."""
    if replicates not in s.obs:
        raise ValueError(f"Column not found in obs: {replicates}.")
    code = _own_sets(s.obs[replicates])
    if np.bincount(code).max() < 2:
        raise ValueError(f"'{method}' needs replicates, but every sample has its own value in '{replicates}'.")
    return code


def _whole(k):
    if k != int(k) or k < 1:
        raise ValueError("k must be a whole number of at least 1.")
    return int(k)


def _ruv3(x, sets, controls, k):
    """RUV-III, written from the paper. Feature means are kept."""
    mean = x.mean(axis=0)
    z = x - mean
    member = (sets[:, None] == np.unique(sets)).astype(float)
    within = z - member @ ((member.T @ z) / member.sum(axis=0)[:, None])  # What differs between replicates.
    u, d, _ = np.linalg.svd(within, full_matrices=False)
    most = min(int((d > d[0] * 1e-10).sum()), len(controls))
    if k > most:
        raise ValueError(f"These replicates and controls allow at most {most} factors, so lower k.")
    loading = u[:, :k].T @ z
    factor = np.linalg.lstsq(loading[:, controls].T, z[:, controls].T, rcond=None)[0].T
    return z - factor @ loading + mean


@CORRECT_METHODS.add("ruv3", "Remove factors that differ between replicates (RUV-III)")
def _run_ruv3(s, replicates=None, controls=None, k=2):
    k = _whole(k)
    if replicates is None:
        if s.reference not in s.obs:
            raise ValueError("'ruv3' needs `replicates`: the column whose equal values mark replicates of one sample.")
        shared = s.references("ruv3")
        if shared.sum() < 2:
            raise ValueError("'ruv3' needs at least two shared reference samples, or the setting `replicates`.")
        sets = np.where(shared, 0, 1 + np.arange(len(shared)))
        s.notes.append("The shared reference samples served as replicates of one sample.")
    else:
        sets = _replicate_sets(s, "ruv3", replicates)
    for name in s.protected:
        if (s.obs[name].groupby(sets).nunique() > 1).any():
            raise ValueError(f"Replicates of one sample differ in '{name}', so its effect would be removed. Check the "
                             "column that marks the replicates.")
    # Batches are linked when replicates of one sample were measured in both.
    group = np.arange(s.codes.max() + 1)
    for i in np.flatnonzero(np.bincount(sets) > 1):
        joined = group[s.codes[sets == i]]
        group[np.isin(group, joined)] = joined.min()
    if len(group) > 1 and len(np.unique(group)) == len(group):
        raise ValueError("No sample has replicates in different batches, so 'ruv3' cannot learn how batches differ.")
    if len(np.unique(group)) > 1:
        s.notes.append("Replicates do not link all batches with each other, so differences between some batches may stay.")
    if controls is None:
        s.notes.append("No control features were named, so all features served as controls. Biology that changes many "
                       "features can then be weakened.")
        found = np.arange(s.x.shape[1])
    else:
        found = _find_controls(s, "ruv3", controls)
    return _ruv3(s.x, sets, found, k)


@COUNT_METHODS.add("ruvseq", "Factors estimated from control genes or replicates (RUVSeq)")
def _run_ruvseq(s, controls=None, replicates=None, k=1):
    """RUVg, or RUVs when replicates are given; gives the counts of RUVSeq (Artistic-2.0)."""
    found, k, y = _find_controls(s, "ruvseq", controls), _whole(k), np.log(s.x + 1)
    if replicates is None:
        c = y[:, found]
        u, d, _ = np.linalg.svd(c - c.mean(axis=0), full_matrices=False)
        w = u[:, :min(k, int((d > 1e-8).sum()))]
        fit = w @ (w.T @ y)
    else:
        sets = pd.Series(_replicate_sets(s, "ruvseq", replicates))
        y_table = pd.DataFrame(y)
        within = (y_table - y_table.groupby(sets).transform("mean")).to_numpy()
        _, d, v = np.linalg.svd(within, full_matrices=False)
        v = v[:min(k, int((d > 1e-8).sum()))]
        fit = np.linalg.lstsq(v[:, found].T, y[:, found].T, rcond=None)[0].T @ v
    return np.maximum(np.round(np.exp(y - fit) - 1), 0)
