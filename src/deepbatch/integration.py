"""Count-level correction and single-cell integration through the original packages."""
import contextlib
import io
import logging
import math
import random
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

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
    'ruvseq' estimates k unwanted factors from controls, genes that should not
    differ between groups (RUVg), and also from replicates if that column of obs
    is named: its equal values mark replicate samples (RUVs).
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


@contextlib.contextmanager
def _training(scvi, seed):
    """Fix the seed and hold back progress messages; put the caller's settings and random numbers back afterwards."""
    from torch.random import fork_rng
    logs = [logging.getLogger(name) for name in ("scvi", "lightning.pytorch", "lightning.fabric")]
    levels, old, state, draws = [g.level for g in logs], scvi.settings.seed, np.random.get_state(), random.getstate()
    with warnings.catch_warnings(), fork_rng(devices=[]):
        warnings.filterwarnings("ignore", module=r"lightning|scvi\.dataloaders")
        try:
            for g in logs:
                g.setLevel(logging.ERROR)
            scvi.settings.seed = seed
            yield
        finally:
            scvi.settings.seed = old
            np.random.set_state(state)
            random.setstate(draws)
            for g, level in zip(logs, levels):
                g.setLevel(level)


def _train_scvi(s, epochs, kind=None, unlabeled=None, label_epochs=None):
    """Latent embedding of scVI, or of scANVI when the cell types `kind` are given."""
    if (s.x < 0).any() or (s.x != np.floor(s.x)).any():
        raise ValueError("scVI and scANVI need raw, nonnegative integer counts.")
    scvi, anndata = _module("scvi", "scvi"), _module("anndata", "scvi")
    a = anndata.AnnData(s.x.astype(np.float32), obs=pd.DataFrame({"batch": s.batch.to_numpy()},
                                                                 index=s.data.index.astype(str)))
    # On the CPU a seed always gives the same result. scVI alone may also use a GPU.
    how = dict(accelerator="auto" if kind is None else "cpu", enable_progress_bar=False, logger=False)
    with _training(scvi, s.seed):
        scvi.model.SCVI.setup_anndata(a, batch_key="batch")
        model = scvi.model.SCVI(a, n_latent=min(s.components, 10))
        model.train(max_epochs=epochs, **how)
        if kind is not None:
            a.obs["cell_type"] = kind
            model = scvi.model.SCANVI.from_scvi_model(model, unlabeled, labels_key="cell_type")
            # scANVI trains on 90% of the labelled and of the other cells, and stops with an error when the last
            # mini-batch of either the labelled or all training cells holds a single cell.
            known = math.ceil(0.9 * (kind != unlabeled).sum())
            both = known + math.ceil(0.9 * (kind == unlabeled).sum())
            size = next(k for k in range(128, 1, -1) if known % k != 1 and both % k != 1)
            model.train(max_epochs=label_epochs, train_size=0.9, batch_size=size, **how)
        return model.get_latent_representation()


@INTEGRATION_METHODS.add("scvi", "scVI on raw counts")
def _run_scvi(s, epochs=None):
    return _train_scvi(s, epochs)


@INTEGRATION_METHODS.add("scanvi", "scVI on raw counts, guided by known cell types (scANVI)")
def _run_scanvi(s, cell_type=None, unlabeled="unknown", epochs=None, label_epochs=None):
    if cell_type is None or cell_type not in s.obs:
        raise ValueError("'scanvi' needs `cell_type`: the name of a column of obs that holds known cell types.")
    kind, unlabeled = s.obs[cell_type], str(unlabeled)
    kind = kind.astype(object).where(kind.notna(), unlabeled).astype(str)
    kind = kind.where(kind.str.lower() != unlabeled.lower(), unlabeled).to_numpy(object)
    known = kind != unlabeled
    batches = s.batch[known].groupby(kind[known]).nunique()
    if len(batches) < 2:
        raise ValueError(f"'scanvi' needs at least two known cell types in '{cell_type}'. Without them, use 'scvi'.")
    if known.all() and batches.max() < 2:
        raise ValueError("No cell type occurs in more than one batch, so batch and cell type cannot be separated.")
    return _train_scvi(s, epochs, kind, unlabeled, label_epochs)


def _liger(cells, components, lam, seed):
    """Runs pyliger on one AnnData per batch, without its printed output and with NumPy's random state put back."""
    state = np.random.get_state()
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            pyliger = _module("pyliger", "liger")
            out = pyliger.create_liger(cells)
            pyliger.normalize(out)
            pyliger.select_genes(out)
            if len(out.var_genes) < 2:
                raise ValueError("LIGER found no genes that vary more than chance between cells.")
            pyliger.scale_not_center(out)
            k = min(components, len(out.var_genes) - 1, min(a.n_obs for a in out.adata_list) - 1)
            pyliger.optimize_ALS(out, k=k, value_lambda=lam, rand_seed=seed)
            pyliger.quantile_norm(out, rand_seed=seed)
    finally:
        np.random.set_state(state)
    return [(a.obsm["H"], a.obsm["H_norm"]) for a in out.adata_list]


@INTEGRATION_METHODS.add("liger", "Integrative nonnegative matrix factorisation of raw counts (LIGER, pyliger)")
def _run_liger(s, lam=5.0):
    if (s.x < 0).any() or (s.x != np.floor(s.x)).any():
        raise ValueError("LIGER needs raw counts. prepare() returns log-normalised values; pass the counts you gave "
                         "to it.")
    names = s.batch.unique()
    parts = [np.flatnonzero(s.codes == i) for i in range(len(names))]
    sizes = np.array([len(p) for p in parts])
    if sizes.min() < 20:  # the alignment looks for 20 neighbours inside each batch
        raise ValueError("LIGER needs at least 20 cells in every batch.")
    if not s.x.any(axis=1).all():
        raise ValueError("Some cells have no counts; remove them first.")
    anndata = _module("anndata", "liger")
    genes = pd.DataFrame(index=pd.Index(s.data.columns.astype(str), name="gene"))
    cells = [anndata.AnnData(sparse.csr_matrix(s.x[p]), obs=pd.DataFrame(index=pd.Index(p.astype(str), name="cell")),
                             var=genes.copy(), uns={"sample_name": b}) for b, p in zip(names, parts)]
    # pyliger subtracts one from its seed, and NumPy refuses a negative one.
    fits = _liger(cells, s.components, lam, s.seed + 1)
    z = np.empty((len(s.x), fits[0][1].shape[1]))
    for p, (_, aligned) in zip(parts, fits):
        z[p] = aligned
    if sizes.min() < 200:
        s.notes.append(f"Fewer than 200 cells in {', '.join(names[sizes < 200])}. LIGER may mix up cell types there, "
                       "because it needs about 20 cells of each type in every batch.")
    # Batches are aligned to the largest one. Groups of fewer than 20 cells are skipped, and pyliger does not say so.
    skipped = [b for i, b in enumerate(names) if i != sizes.argmax() and np.array_equal(*fits[i])]
    if skipped:
        s.notes.append(f"LIGER could not align {', '.join(skipped)} with the largest batch: no group of similar cells "
                       "has 20 cells in both. Use fewer components.")
    return z


def integrate(data, obs, *, method="harmony", batch="batch", components=30, seed=0, **options):
    """Integrate cells across batches and return a corrected embedding.

    data: for Harmony an embedding such as Prepared.embedding; for Scanorama a
    cells-by-genes log-expression matrix; for scVI, scANVI and LIGER raw counts. Use the
    result for clustering and visualisation; it is not a corrected expression matrix.
    options: settings of the method, such as theta (mixing strength) for Harmony
    or epochs (training length) for scVI. None keeps the method's own default.
    'liger' takes lam: higher values penalise what is specific to one batch more. It aligns every batch to the
    largest one and suits batches of 200 cells or more.
    'scanvi' first trains scVI for `epochs`, then for `label_epochs` with the known
    cell types in the obs column `cell_type`. Cells marked `unlabeled`, or with a
    missing value there, are placed by their expression alone. The embedding is
    trained to separate the given cell types, so it is no evidence that they are right.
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
    for note in s.notes:
        warnings.warn(note, stacklevel=2)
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
