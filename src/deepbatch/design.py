"""Checks on whether batch and biology can be separated at all."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import _align, _labels

CONFOUNDED = ("Batch and the protected covariates are fully confounded and there are no shared reference samples in "
              "every batch. No method can separate them. Add bridging samples, or analyse each batch separately and "
              "combine the results.")


@dataclass
class DesignCheck:
    """status is 'balanced', 'partial' or 'confounded'."""
    status: str
    batch_sizes: pd.Series
    association: pd.Series
    tables: dict
    messages: list


def cramers_v(a, b):
    """Uncorrected Cramer's V between two label vectors, in [0, 1]."""
    table = pd.crosstab(np.asarray(a), np.asarray(b)).to_numpy(dtype=float)
    k = min(table.shape) - 1
    if k < 1:
        return np.nan
    expected = np.outer(table.sum(1), table.sum(0)) / table.sum()
    return float(np.sqrt(((table - expected) ** 2 / expected).sum() / (table.sum() * k)))


def _encode(cov):
    if cov is None or cov.shape[1] == 0:
        return np.empty((0 if cov is None else len(cov), 0))
    return pd.get_dummies(cov, drop_first=True, dtype=float).to_numpy(dtype=float)


def check_design(batch, protected=None):
    """Classify a study design before correcting it.

    'confounded' means that batch is not estimable once the protected covariates
    are in the model, so no method can separate them without shared references.
    """
    batch = _labels(batch, batch.index)
    codes, levels = pd.factorize(batch)
    if len(levels) < 2:
        raise ValueError("At least two observed batches are required.")
    sizes = batch.value_counts(sort=False)
    messages, association, tables = [], {}, {}
    status = "balanced"
    if (sizes < 2).any():
        messages.append("Some batches contain a single sample.")
    if protected is not None and protected.shape[1]:
        cov = _align(protected, batch.index)
        for name in cov:
            col = cov[name]
            if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
                x = col.to_numpy(float)
                total = ((x - x.mean()) ** 2).sum()
                means = pd.Series(x).groupby(codes).transform("mean").to_numpy()
                value = np.sqrt(((means - x.mean()) ** 2).sum() / total) if total > 0 else np.nan
            else:
                value = cramers_v(batch, col)
                tables[name] = pd.crosstab(batch, col)
            association[name] = value
        base = np.column_stack((np.ones(len(batch)), _encode(cov)))
        ind = (codes[:, None] == np.arange(1, len(levels))).astype(float)
        gained = np.linalg.matrix_rank(np.column_stack((base, ind))) - np.linalg.matrix_rank(base)
        if gained < ind.shape[1]:
            status = "confounded"
            messages.append("Batch and the protected covariates cannot be separated in this design.")
        elif np.nanmax(list(association.values()) + [0]) > 0.1:
            status = "partial"
            messages.append("Batch is associated with a protected covariate; keep it in the model.")
    return DesignCheck(status, sizes, pd.Series(association, dtype=float), tables, messages)
