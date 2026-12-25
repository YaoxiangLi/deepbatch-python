"""Batch correction behind a single `correct` call."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Each of these modules adds its methods to the table, in this order.
from . import (_general, _combat, _wrapped, _qc, _factors, _ruv, _shrinkage, _drift, _standards, _cytometry,  # noqa: F401
               _microbiome)  # noqa: F401
from ._shrinkage import worth_correcting
from ._table import CORRECT_METHODS, Study
from .design import CONFOUNDED, check_design
from .model import _labels, _marked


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


def _choose(s):
    """The automatic choice and the reason for it."""
    if s.design.status == "confounded":
        shared = _marked(s.obs, s.reference)
        if shared is not None and shared.groupby(s.batch).sum().min() >= 2:
            return "ratio", "Batch and biology are confounded, but every batch has shared reference samples."
        raise ValueError(CONFOUNDED)
    varied = np.logical_and.reduce([np.ptp(s.x[s.codes == i], axis=0) > 0 for i in np.unique(s.codes)])
    if s.design.batch_sizes.min() < 2 or varied.sum() < 2:
        return "limma", ("Batch can be separated from the protected covariates. ComBat, the usual choice, needs two "
                         "samples in every batch and two features that vary within every batch.")
    return "combat", ("Batch can be separated from the protected covariates, and ComBat had the lowest error of the "
                      "established methods in the deepbatch benchmark.")


def _supplied(function, s):
    """Run a user's own correction and check what it returns."""
    y = function(s.data.copy(), s.batch.copy(), None if s.cov is None else s.cov.copy())
    y = y.loc[s.data.index, s.data.columns] if isinstance(y, pd.DataFrame) else y
    y = np.asarray(y, float)
    if y.shape != s.x.shape or not np.isfinite(y).all():
        raise ValueError("The function must return finite values for the same samples and features.")
    return y


def correct(data, obs, *, method="auto", batch="batch", protected=(), reference="reference", order="order", **options):
    """Correct a samples-by-features analysis-scale DataFrame.

    method: a key of CORRECT_METHODS, 'auto', or your own function of the data,
    the batch labels and the protected covariates that returns corrected data.
    Auto picks ComBat when batch can be separated from the protected covariates
    ('limma' if a batch has a single sample), the shared-reference ratio when only references can separate
    batch from biology, and stops when neither is possible. It warns when the
    batch shifts look too small to be worth removing.
    options: settings of the chosen method, such as controls for 'ruvg' or jobs
    for 'serrf'. `list_methods` shows them with their defaults. Those of 'combat'
    and 'recombat' are explained in `fit_correction`. 'longcombat' needs subject,
    the name of the column that tells which samples come from the same subject.
    'ruv3' learns k unwanted factors from replicates, the name of a column whose
    equal values mark replicates of one sample, measured in different batches.
    Without it, the shared reference samples are the replicates. It also uses
    controls, features that should not differ between groups; name them if you
    can.
    'standard_mean', 'nomis', 'ccmn' and 'bmis' use standards, the names of the
    internal standards added to every sample, and expect log2 values. 'ccmn'
    keeps the protected covariates out of the correction and removes the given
    number of components (the original picks it by cross-validation). 'bmis'
    gives each feature the standard that lowers its RSD in the reference samples
    most, if that is by more than min_gain and the RSD was above min_rsd.
    Corrected values are for exploration, clustering and prediction. For
    differential testing, model batch directly on the original data.
    """
    protected = [protected] if isinstance(protected, str) else list(protected)
    missing = {batch, *protected} - set(obs)
    if missing:
        raise ValueError(f"Columns not found in obs: {', '.join(sorted(missing))}.")
    if not callable(method) and method != "auto" and method not in CORRECT_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from: auto, {', '.join(CORRECT_METHODS)}.")
    b = _labels(obs[batch], data.index)
    obs = obs.loc[data.index]
    design = check_design(b, obs[protected] if protected else None)
    s = Study(data, obs, b, protected, design, reference, order, notes=list(design.messages))
    reason = "Chosen by the user."
    if method == "auto":
        method, reason = _choose(s)
        if method != "ratio" and not worth_correcting(data, b, s.cov):
            s.notes.append("The estimated batch shifts are no larger than their own error, so correcting may add more "
                           "noise than it removes. Compare the result with method='none'. If samples differ in known "
                           "ways, such as material or tissue, protect those columns too: undeclared differences count "
                           "as noise and can hide a batch effect.")
        shared = _marked(obs, reference)
        if shared is not None and order in obs and pd.api.types.is_numeric_dtype(obs[order]):
            qc = obs[order].where(shared).groupby(b).nunique()
            if qc.min() >= 4:
                s.notes.append("Shared QC samples and run order are available, so 'qc_drift' may also remove drift "
                               "within batches; compare the two.")
    if callable(method):
        y, method = _supplied(method, s), getattr(method, "__name__", "custom")
    else:
        y = CORRECT_METHODS.call(method, s, options)
    return CorrectionResult(pd.DataFrame(y, index=data.index, columns=data.columns), data, obs, method, reason, design,
                            s.notes, dict(batch=batch, protected=protected, reference=reference, order=order, **options))
