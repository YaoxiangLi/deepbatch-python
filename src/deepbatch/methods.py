"""Batch-correction methods behind a single `correct` call."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .correction import fit_correction
from .design import _encode, check_design
from .model import _labels, _matrix, fit_batch


@dataclass
class CorrectionResult:
    """Corrected matrix with everything needed to audit or report it."""
    matrix: pd.DataFrame
    before: pd.DataFrame
    obs: pd.DataFrame
    method: str
    reason: str
    design: object
    warnings: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    def __repr__(self):
        return (f"<CorrectionResult: {self.method}, {self.matrix.shape[0]} samples x "
                f"{self.matrix.shape[1]} features, design={self.design.status}>")


def _codes(batch, index):
    return pd.factorize(_labels(batch, index))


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


def _ruvg(x, controls, k):
    """Remove k factors estimated from control features (RUVg on a log scale)."""
    c = x[:, controls]
    u, s, _ = np.linalg.svd(c - c.mean(0), full_matrices=False)
    k = min(k, int((s > s[0] * 1e-10).sum()))
    w = u[:, :k]
    return x - w @ np.linalg.lstsq(w, x - x.mean(0), rcond=None)[0]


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


CORRECT_METHODS = {
    "none": "No correction",
    "limma": "Linear-model batch offsets with protected covariates (limma removeBatchEffect)",
    "combat": "Empirical Bayes location and scale (ComBat)",
    "ratio": "Offsets from a shared reference material in every batch",
    "center_mean": "Per-batch mean centring",
    "center_median": "Per-batch median centring",
    "zscore": "Per-batch mean and variance alignment",
    "quantile": "Quantile normalisation across samples",
    "qc_drift": "QC-based local-linear run-order drift correction",
    "ruvg": "Remove factors estimated from control features",
    "shrink": "Experimental: linear-model offsets shrunk towards zero",
}
_IGNORES_BIOLOGY = {"center_mean", "center_median", "zscore"}


def _choose(design, obs, b, reference):
    has_ref = False
    if reference and reference in obs:
        flags = obs[reference].astype(bool)
        has_ref = pd.crosstab(b, flags).get(True, pd.Series(0, index=b.unique())).min() >= 2
    if design.status == "confounded":
        if has_ref:
            return "ratio", "Batch and biology are confounded, but every batch has shared reference samples."
        raise ValueError("Batch and the protected covariates are fully confounded and there are no shared "
                         "reference samples in every batch. No method can separate them. Add bridging "
                         "samples, or analyse each batch separately and combine the results.")
    return "limma", "Batch is estimable with the protected covariates in the model."


def correct(data, obs, *, method="auto", batch="batch", protected=(), reference="reference", order="order",
            controls=None, k=2):
    """Correct a samples-by-features analysis-scale DataFrame.

    method: a key of CORRECT_METHODS, or 'auto'. Auto picks limma-style offsets
    when batch is estimable and the shared-reference ratio when only references
    can separate batch from biology, and stops when neither is possible.
    Corrected values are for exploration, clustering and prediction. For
    differential testing, model batch directly on the original data.
    """
    if isinstance(protected, str):
        protected = [protected]
    protected = list(protected)
    missing = {batch, *protected} - set(obs)
    if missing:
        raise ValueError(f"Columns not found in obs: {', '.join(sorted(missing))}.")
    if method != "auto" and method not in CORRECT_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from: auto, {', '.join(CORRECT_METHODS)}.")
    x = _matrix(data)
    b = _labels(obs[batch], data.index)
    obs = obs.loc[data.index]
    cov = obs[protected] if protected else None
    design = check_design(b, cov)
    codes, _ = _codes(b, data.index)
    notes = list(design.messages)
    reason = "Chosen by the user."
    if method == "auto":
        method, reason = _choose(design, obs, b, reference)
        if reference in obs and order in obs and pd.api.types.is_numeric_dtype(obs[order]):
            qc = obs[order].where(obs[reference].astype(bool)).groupby(b).nunique()
            if qc.min() >= 4:
                notes.append("Shared QC samples and run order are available, so 'qc_drift' may also remove drift within batches; compare the two.")
    if method in _IGNORES_BIOLOGY and design.status != "balanced":
        notes.append(f"'{method}' ignores the protected covariates and will remove real biology in this design.")
    if design.status == "confounded" and method in _IGNORES_BIOLOGY:
        raise ValueError(f"'{method}' would remove the biology here: batch and protected covariates are confounded.")
    if method == "none":
        y = x.copy()
    elif method == "limma":
        y = fit_batch(data, b, cov).correct(data, b).to_numpy()
    elif method == "shrink":
        offsets, _ = shrunken_offsets(data, b, cov)
        y = x - offsets.loc[b.tolist()].to_numpy()
    elif method in ("combat", "ratio", "qc_drift"):
        meta = obs[protected].copy()
        meta["batch"] = b
        if method != "combat":
            if reference not in obs:
                raise ValueError(f"'{method}' needs a Boolean '{reference}' column marking shared reference samples.")
            meta["reference"] = obs[reference]
        if method == "qc_drift":
            if order not in obs:
                raise ValueError(f"'qc_drift' needs a numeric run-order column named '{order}'.")
            meta["order"] = obs[order]
        name = "reference" if method == "ratio" else method
        y = fit_correction(data, meta, name, protected=protected if method == "combat" else ()).transform(
            data, meta).to_numpy()
    elif method == "center_mean":
        y = _center(x, codes, "mean")
    elif method == "center_median":
        y = _center(x, codes, "median")
    elif method == "zscore":
        y = _zscore(x, codes)
    elif method == "quantile":
        y = _quantile(x)
        notes.append("Quantile normalisation aligns whole samples and may leave feature-level batch effects.")
    elif method == "ruvg":
        if controls is None or not len(controls):
            raise ValueError("'ruvg' needs `controls`: features that should not differ between biological groups.")
        idx = data.columns.get_indexer(controls)
        if (idx < 0).any():
            raise ValueError("Some control features are not in the data.")
        y = _ruvg(x, idx, k)
    return CorrectionResult(pd.DataFrame(y, index=data.index, columns=data.columns), data, obs, method, reason,
                            design, notes, dict(batch=batch, protected=protected, reference=reference, order=order))
