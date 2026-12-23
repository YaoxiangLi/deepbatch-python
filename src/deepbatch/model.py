"""Fixed-effects estimates for independent observations and additive batch shifts."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t


def _matrix(data, *, allow_missing=False):
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Supply a nonempty samples-by-features DataFrame.")
    for axis in (data.index, data.columns):
        if not axis.is_unique or axis.hasnans:
            raise ValueError("Sample and feature identifiers must be unique and observed.")
    values = data.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any() or (not allow_missing and np.isnan(values).any()):
        raise ValueError("Check for missing or infinite measurements.")
    return values


def _align(obj, index):
    if not isinstance(obj, (pd.Series, pd.DataFrame)) or not obj.index.is_unique:
        raise ValueError("Supply uniquely sample-indexed metadata.")
    if len(obj) != len(index) or not index.isin(obj.index).all():
        raise ValueError("Sample identifiers in the matrix and metadata must match.")
    obj = obj.reindex(index)
    if obj.isna().to_numpy().any():
        raise ValueError("Metadata contains missing values.")
    return obj


def _labels(series, index):
    if not isinstance(series, pd.Series):
        raise ValueError("Supply labels as a sample-indexed Series.")
    return _align(series, index)


_FLAGS = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}


def _flags(obs, name):
    """A True/False column, which may also hold 1/0 or the words as text."""
    out = obs[name].astype(str).str.lower().map(_FLAGS)
    if out.isna().any():
        raise ValueError(f"Column '{name}' must hold True or False for every sample.")
    return out.astype(bool)


def _marked(obs, name="reference"):
    """The flags, or None without such a column. A `reference` column about something else, such as a genome, counts as
    none."""
    if name not in obs or (name == "reference" and not obs[name].astype(str).str.lower().isin(_FLAGS).any()):
        return None
    return _flags(obs, name)


def _own_sets(v):
    """Number of the set of each sample. A sample with a missing or blank value is a set of its own."""
    code = pd.factorize(v.where(v.astype(str).str.strip() != ""))[0]
    code[code < 0] = code.max() + 1 + np.arange((code < 0).sum())
    return code


def _dummies(cov):
    """Indicators of the categories that occur, without the first one, next to the numeric columns."""
    cov = cov.apply(lambda v: v.cat.remove_unused_categories() if isinstance(v.dtype, pd.CategoricalDtype) else v)
    return pd.get_dummies(cov, drop_first=True, dtype=float)


@dataclass
class BatchFit:
    features: pd.DataFrame
    global_scores: pd.Series
    offsets: pd.DataFrame
    residual_df: int
    condition_number: float
    _batch: pd.Series
    _batch_cov: np.ndarray
    _noise: np.ndarray

    def correct(self, data, batch):
        """Subtract fitted shifts on the original analysis scale for known batches."""
        return _subtract(data, batch, self.offsets)

    def batch_contrast(self, batch, reference, confidence=0.95):
        """Adjusted batch minus reference, with pointwise model-based t intervals."""
        if batch == reference or not 0 < confidence < 1:
            raise ValueError("Specify distinct batches and confidence between zero and one.")
        levels = self.offsets.index
        if batch not in levels or reference not in levels:
            raise ValueError("Both batch labels must occur in the fitted samples.")
        weights = np.zeros(len(levels))
        weights[levels.get_loc(batch)] = 1
        weights[levels.get_loc(reference)] = -1
        return self._linear_contrast(weights, confidence)

    def contrast_distortion(self, group, *, case, control, confidence=0.95):
        """Estimated technical contribution to an unadjusted case-minus-control mean."""
        if case == control or not 0 < confidence < 1:
            raise ValueError("Specify distinct groups and confidence between zero and one.")
        groups = _labels(group, self._batch.index)
        if case not in groups.values or control not in groups.values:
            raise ValueError("Both contrast groups must occur in the fitted samples.")
        def fractions(label):
            return (self._batch[groups == label].value_counts(normalize=True)
                    .reindex(self.offsets.index, fill_value=0).to_numpy())
        weights = fractions(case) - fractions(control)
        result = self._linear_contrast(weights, confidence)
        return result.drop(columns="standard_error").rename(columns={"estimate": "distortion"})

    def _linear_contrast(self, weights, confidence):
        estimate = weights @ self.offsets.to_numpy()
        w = weights[1:]  # the first batch is the reference in the fitted design
        se = np.sqrt(max(0.0, w @ self._batch_cov @ w) * self._noise)
        margin = t.ppf((1 + confidence) / 2, self.residual_df) * se
        return pd.DataFrame({"estimate": estimate, "standard_error": se, "lower": estimate - margin,
                             "upper": estimate + margin}, index=self.offsets.columns)


def _subtract(data, batch, offsets):
    values = _matrix(data)
    labels = _labels(batch, data.index)
    if not data.columns.equals(offsets.columns):
        raise ValueError("Feature names and order must match calibration.")
    if not labels.isin(offsets.index).all():
        raise ValueError("No calibration for one or more batches.")
    corrected = values - offsets.loc[labels.tolist()].to_numpy()
    return pd.DataFrame(corrected, index=data.index, columns=data.columns)


def fit_batch(data, batch, protected=None):
    """Fit a shared design across features. Numeric covariates are continuous;
    string/category covariates are treatment-coded. Include the biological group
    in protected when estimating distortion of a group comparison.
    """
    y = _matrix(data)
    batch = _labels(batch, data.index).copy()
    codes, levels = pd.factorize(batch, sort=False)
    if len(levels) < 2:
        raise ValueError("At least two observed batches are required.")
    reduced = np.ones((len(data), 1))
    if protected is not None:
        if not isinstance(protected, pd.DataFrame) or not protected.columns.is_unique:
            raise ValueError("protected must be a DataFrame with unique column names.")
        cov = _align(protected, data.index)
        encoded = _dummies(cov)
        reduced = np.column_stack((reduced, encoded.to_numpy(dtype=float)))
    indicators = (codes[:, None] == np.arange(1, len(levels))).astype(float)
    design = np.column_stack((reduced, indicators))
    if not np.isfinite(design).all():
        raise ValueError("Design contains nonfinite covariates.")
    q, r = np.linalg.qr(design, mode="reduced")
    singular_values = np.linalg.svd(r, compute_uv=False)
    tolerance = max(design.shape) * np.finfo(float).eps * singular_values[0]
    if np.count_nonzero(singular_values > tolerance) < design.shape[1]:
        raise ValueError("Design is rank deficient or nonfinite; check confounding and redundant covariates.")
    df = len(data) - design.shape[1]
    if df < 1:
        raise ValueError("Insufficient residual degrees of freedom: too few samples for this many batches and groups.")
    y = y - y.mean(axis=0)
    y[:, np.ptp(data.to_numpy(dtype=float), axis=0) == 0] = 0
    scores = q.T @ y
    k = reduced.shape[1]
    # The first k orthonormal columns span the protected design.
    extra = np.sum(scores[k:] ** 2, axis=0)
    residual = np.sum((y - q @ scores) ** 2, axis=0)
    total = np.sum(y ** 2, axis=0)
    remaining = residual + extra
    partial = np.divide(extra, remaining, out=np.full_like(extra, np.nan),
                        where=(remaining > np.finfo(float).eps * total))
    features = pd.DataFrame({"partial_r2": partial,
                             "adjusted_partial_r2": 1 - (1 - partial) * (len(y) - k) / df},
                            index=data.columns)
    total_ss = total.sum()
    remaining_ss = remaining.sum()
    share_remaining = adjusted_remaining = np.nan
    if remaining_ss > np.finfo(float).eps * total_ss:
        share_remaining = extra.sum() / remaining_ss
        adjusted_remaining = 1 - (residual.sum() / df) / (remaining_ss / (len(y) - k))
    global_scores = pd.Series({
        "batch_share_total": extra.sum() / total_ss if total_ss > 0 else np.nan,
        "batch_share_remaining": share_remaining,
        "adjusted_batch_share_remaining": adjusted_remaining,
    })
    coef = np.linalg.solve(r, scores)
    offsets = np.vstack((np.zeros(data.shape[1]), coef[k:]))
    offsets -= np.average(offsets, axis=0, weights=np.bincount(codes))
    inv_r = np.linalg.solve(r, np.eye(len(r)))
    return BatchFit(features, global_scores, pd.DataFrame(offsets, index=levels, columns=data.columns),
                    df, float(singular_values[0] / singular_values[-1]), batch,
                    inv_r[k:] @ inv_r[k:].T, residual / df)


def reference_correct(data, batch, references, reference_batch):
    """Align batches to the equally weighted mean of common-material batch means.

    references must measure the same reference material in every target batch.
    The reference response must transfer to study samples on the supplied scale.
    """
    _matrix(references)
    labels = _labels(reference_batch, references.index)
    means = references.groupby(labels, observed=True, sort=False).mean()
    if len(means) < 2:
        raise ValueError("At least two reference batches are required.")
    return _subtract(data, batch, means - means.mean(axis=0))


def reference_dispersion(references, reference_batch):
    """RMS Euclidean spread of replicate references around each batch mean.

    Uses n-1 degrees of freedom. Supply the same material and feature scales
    across batches. Singleton batches have undefined spread.
    """
    x = _matrix(references)
    labels = _labels(reference_batch, references.index)
    groups = pd.DataFrame(x, index=references.index).groupby(labels, observed=True, sort=False)
    centered = x - groups.transform("mean").to_numpy()
    squared = pd.Series(np.sum(centered ** 2, axis=1), index=references.index)
    summary = squared.groupby(labels, observed=True, sort=False).agg(["size", "sum"])
    return pd.DataFrame({"n": summary["size"], "rms_distance":
                         np.sqrt(summary["sum"] / (summary["size"] - 1).replace(0, np.nan))})

