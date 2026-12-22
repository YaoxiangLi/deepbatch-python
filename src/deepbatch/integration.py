"""Count-level correction and single-cell integration through the original packages."""
import warnings

import numpy as np
import pandas as pd

from ._table import COUNT_METHODS, INTEGRATION_METHODS, Study
from .design import _encode, check_design
from .detection import lisi
from .model import _labels, _matrix


def _module(name, extra):
    import importlib
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(f"Install the optional dependency first: pip install 'deepbatch[{extra}]'.") from exc


def batch_balanced_neighbors(data, obs, *, batch="batch", neighbors=3):
    """Neighbour graph in which every cell is linked to its nearest cells in each batch (BBKNN).

    data: an embedding such as Prepared.embedding. Returns a sparse cells-by-cells
    matrix of connection strengths for clustering or UMAP. The embedding itself
    is not corrected.
    """
    x = _matrix(data)
    b = _labels(obs[batch], data.index).astype(str)
    if b.nunique() < 2 or b.value_counts().min() < neighbors:
        raise ValueError("Supply at least two batches, each with at least as many cells as neighbours.")
    run = _module("bbknn", "neighbors").matrix.bbknn
    return run(x, b.to_numpy(), neighbors_within_batch=neighbors, n_pcs=x.shape[1], computation="cKDTree")[1]


@COUNT_METHODS.add("combat_seq", "Negative-binomial ComBat for raw counts (ComBat-seq, InMoose)")
def _run_combat_seq(s):
    if np.bincount(s.codes).min() < 2:
        raise ValueError("ComBat-seq needs at least two samples per batch.")
    seq = _module("inmoose.pycombat", "counts").pycombat_seq
    mod = pd.DataFrame(_encode(s.cov)) if s.protected else None
    return np.asarray(seq(s.x.T.astype(int), s.codes, covar_mod=mod)).T


def correct_counts(counts, obs, *, method="combat_seq", batch="batch", protected=(), **options):
    """Batch-adjust raw counts and return integer counts.

    method: a key of COUNT_METHODS; options are its settings.
    'conqur' is for microbiome counts with many zeros. It moves the whole
    distribution of each taxon, zeros included, to that of one batch, so library
    sizes change too and zeros can become counts. Its settings: reference_batch,
    the batch that the others are moved to (by default the largest), and
    quantiles, the number of levels fitted (fewer run faster). With protected
    covariates it can take minutes.
    """
    if method not in COUNT_METHODS:
        raise ValueError(f"Unknown count method. Choose from: {', '.join(COUNT_METHODS)}.")
    protected = [protected] if isinstance(protected, str) else list(protected)
    x = _matrix(counts)
    if (x < 0).any() or (x != np.floor(x)).any():
        raise ValueError(f"'{method}' needs raw, nonnegative integer counts.")
    b = _labels(obs[batch], counts.index)
    obs = obs.loc[counts.index]
    design = check_design(b, obs[protected] if protected else None)
    if design.status == "confounded":
        raise ValueError("Batch and the protected covariates are fully confounded.")
    s = Study(counts, obs, b, protected, design)
    out = COUNT_METHODS.call(method, s, options)
    for note in s.notes:
        warnings.warn(note, stacklevel=2)
    return pd.DataFrame(out, index=counts.index, columns=counts.columns).round().astype(int)


@INTEGRATION_METHODS.add("harmony", "Harmony on an embedding")
def _run_harmony(s, theta=None):
    if s.x.shape[1] > 200:
        raise ValueError("Harmony works on an embedding; pass Prepared.embedding, not the full matrix.")
    run = _module("harmonypy", "singlecell").run_harmony
    z = np.asarray(run(s.x, pd.DataFrame({"batch": s.batch.to_numpy()}), ["batch"], theta=theta, random_state=s.seed,
                       verbose=False).Z_corr)
    return pd.DataFrame(z if z.shape == s.x.shape else z.T, columns=s.data.columns)


@INTEGRATION_METHODS.add("scanorama", "Scanorama on log-expression")
def _run_scanorama(s):
    parts = [np.flatnonzero(s.codes == i) for i in np.unique(s.codes)]
    low, _ = _module("scanorama", "singlecell").integrate(
        [s.x[i] for i in parts], [list(map(str, s.data.columns))] * len(parts),
        dimred=min(s.components, min(s.x.shape) - 1), verbose=0, seed=s.seed)
    z = np.empty((len(s.x), low[0].shape[1]))
    for i, part in zip(parts, low):
        z[i] = part
    return z


@INTEGRATION_METHODS.add("scvi", "scVI on raw counts")
def _run_scvi(s, epochs=None):
    if (s.x < 0).any() or (s.x != np.floor(s.x)).any():
        raise ValueError("scVI needs raw, nonnegative integer counts.")
    scvi, anndata = _module("scvi", "scvi"), _module("anndata", "scvi")
    old = scvi.settings.seed
    scvi.settings.seed = s.seed
    try:
        a = anndata.AnnData(s.x.astype(np.float32), obs=pd.DataFrame({"batch": s.batch.to_numpy()},
                                                                     index=s.data.index.astype(str)))
        scvi.model.SCVI.setup_anndata(a, batch_key="batch")
        model = scvi.model.SCVI(a, n_latent=min(s.components, 10))
        model.train(max_epochs=epochs, enable_progress_bar=False, logger=False)
        return model.get_latent_representation()
    finally:
        scvi.settings.seed = old


def integrate(data, obs, *, method="harmony", batch="batch", components=30, seed=0, **options):
    """Integrate cells across batches and return a corrected embedding.

    data: for Harmony an embedding such as Prepared.embedding; for Scanorama a
    cells-by-genes log-expression matrix; for scVI raw counts. Use the result for
    clustering and visualisation; it is not a corrected expression matrix.
    options: settings of the method, such as theta (mixing strength) for Harmony
    or epochs (training length) for scVI. None keeps the method's own default.
    A warning is raised when batches still do not mix, which happens when every
    cluster holds one batch only. That can be a failed integration or a real
    absence of shared cells.
    """
    if method not in INTEGRATION_METHODS:
        raise ValueError(f"Unknown method. Choose from: {', '.join(INTEGRATION_METHODS)}.")
    b = _labels(obs[batch], data.index).astype(str)
    if b.nunique() < 2:
        raise ValueError("At least two observed batches are required.")
    s = Study(data, obs.loc[data.index], b, components=components, seed=seed)
    z = INTEGRATION_METHODS.call(method, s, options)
    if not isinstance(z, pd.DataFrame):
        z = pd.DataFrame(z, columns=[f"{method}{i + 1}" for i in range(z.shape[1])])
    out = z.set_axis(data.index)
    if len(out) >= 30:
        possible = 1 / (b.value_counts(normalize=True) ** 2).sum()
        mixed = lisi(out, b).median()
        if mixed < 1 + 0.1 * (possible - 1):
            warnings.warn(f"Batches remain separated after {method} (median LISI {mixed:.2f}, best possible "
                          f"{possible:.2f}). Check for shared cell types, or raise theta for Harmony.", stacklevel=2)
    return out
