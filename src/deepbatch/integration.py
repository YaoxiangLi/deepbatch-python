"""Count-level correction and single-cell integration through the original packages."""
import warnings

import numpy as np
import pandas as pd

from .design import _encode, check_design
from .detection import lisi
from .model import _labels, _matrix


def _module(name, extra):
    import importlib
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(f"Install the optional dependency first: pip install 'deepbatch[{extra}]'.") from exc


def correct_counts(counts, obs, *, method="combat_seq", batch="batch", protected=()):
    """Batch-adjust raw counts with ComBat-seq (InMoose). Returns integer counts."""
    if method != "combat_seq":
        raise ValueError("Unknown count method. Choose from: combat_seq.")
    protected = [protected] if isinstance(protected, str) else list(protected)
    x = _matrix(counts)
    if (x < 0).any() or (x != np.floor(x)).any():
        raise ValueError("ComBat-seq needs raw, nonnegative integer counts.")
    b = _labels(obs[batch], counts.index)
    cov = obs.loc[counts.index, protected] if protected else None
    if check_design(b, cov).status == "confounded":
        raise ValueError("Batch and the protected covariates are fully confounded.")
    if b.value_counts().min() < 2:
        raise ValueError("ComBat-seq needs at least two samples per batch.")
    seq = _module("inmoose.pycombat", "counts").pycombat_seq
    mod = pd.DataFrame(_encode(cov)) if protected else None
    out = np.asarray(seq(x.T.astype(int), pd.factorize(b)[0], covar_mod=mod)).T
    return pd.DataFrame(out, index=counts.index, columns=counts.columns).round().astype(int)


INTEGRATION_METHODS = {"harmony": "Harmony on an embedding", "scanorama": "Scanorama on log-expression"}


def integrate(data, obs, *, method="harmony", batch="batch", components=30, theta=None, seed=0):
    """Integrate cells across batches and return a corrected embedding.

    data: for Harmony an embedding such as Prepared.embedding; for Scanorama a
    cells-by-genes log-expression matrix. Use the result for clustering and
    visualisation; it is not a corrected expression matrix.
    theta: Harmony mixing strength (its own default is 2). A warning is raised
    when batches still do not mix, which happens when every cluster holds one
    batch only. That can be a failed integration or a real absence of shared cells.
    """
    if method not in INTEGRATION_METHODS:
        raise ValueError(f"Unknown method. Choose from: {', '.join(INTEGRATION_METHODS)}.")
    x = _matrix(data)
    b = _labels(obs[batch], data.index).astype(str)
    if b.nunique() < 2:
        raise ValueError("At least two observed batches are required.")
    if method == "harmony":
        if x.shape[1] > 200:
            raise ValueError("Harmony works on an embedding; pass Prepared.embedding, not the full matrix.")
        run = _module("harmonypy", "singlecell").run_harmony
        z = np.asarray(run(x, pd.DataFrame({"batch": b.to_numpy()}), ["batch"], theta=theta, random_state=seed, verbose=False).Z_corr)
        z = z if z.shape == x.shape else z.T
        names = data.columns
    else:
        lib = _module("scanorama", "singlecell")
        parts = [np.flatnonzero(b == level) for level in pd.unique(b)]
        low, _ = lib.integrate([x[i] for i in parts], [list(map(str, data.columns))] * len(parts),
                               dimred=min(components, min(x.shape) - 1), verbose=0, seed=seed)
        z = np.empty((len(x), low[0].shape[1]))
        for i, part in zip(parts, low):
            z[i] = part
        names = [f"scanorama{i + 1}" for i in range(z.shape[1])]
    out = pd.DataFrame(z, index=data.index, columns=names)
    if len(out) >= 30:
        possible = 1 / (b.value_counts(normalize=True) ** 2).sum()
        mixed = lisi(out, b).median()
        if mixed < 1 + 0.1 * (possible - 1):
            warnings.warn(f"Batches remain separated after {method} (median LISI {mixed:.2f}, best possible "
                          f"{possible:.2f}). Check for shared cell types, or raise theta for Harmony.", stacklevel=2)
    return out
