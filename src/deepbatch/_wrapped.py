"""Corrections run by other Python packages."""
import contextlib
import io

import numpy as np
import pandas as pd

from ._table import CORRECT_METHODS


def _neuroharmonize(x, batch, cov, seed):
    """ComBat with a smooth curve for every numeric covariate, by neuroHarmonize."""
    curved = [] if cov is None else [c for c in cov if pd.api.types.is_numeric_dtype(cov[c]) and
                                     not pd.api.types.is_bool_dtype(cov[c]) and cov[c].nunique() > 10]
    if not curved:
        raise ValueError("'neuroharmonize' needs a protected numeric covariate with more than ten values, such as "
                         "age. Without one, use 'combat', which gives the same result.")
    try:
        from neuroHarmonize import harmonizationLearn
    except ImportError as exc:
        raise ImportError("'neuroharmonize' needs the neuroHarmonize package: pip install 'deepbatch[imaging]'. It "
                          "asks for NumPy below 2, so a separate environment is safest.") from exc
    table = pd.get_dummies(cov.reset_index(drop=True), drop_first=True, dtype=float)
    smooth = [f"c{i}" for i, c in enumerate(table) if c in curved]
    table.columns = [f"c{i}" for i in range(table.shape[1])]
    table.insert(0, "SITE", batch.astype(str).to_numpy())
    state = np.random.get_state()  # The package sets the global seed.
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return np.asarray(harmonizationLearn(x.copy(), table, smooth_terms=smooth, seed=seed)[1])
    finally:
        np.random.set_state(state)


def _cytonorm(x, batch, ref, *, clusters=10):
    """CytoNorm on cells by transformed markers, by cytonormpy."""
    counts = batch[ref].value_counts().reindex(batch.unique(), fill_value=0)
    if counts.min() < 100:
        raise ValueError("'cytonorm' needs at least 100 reference cells in every batch.")
    try:
        import anndata
        import cytonormpy
        from sklearn.cluster import KMeans
    except ImportError as exc:
        raise ImportError("Install the optional dependency first: pip install 'deepbatch[cytometry]'.") from exc
    names = [f"m{i}" for i in range(x.shape[1])]
    b = batch.astype(str).to_numpy()
    # CytoNorm skips clusters with under 50 reference cells in a batch and leaves them as they are.
    for k in range(clusters, 1, -1):
        cells = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(x[ref])
        if pd.crosstab(cells, b[ref]).to_numpy().min() >= 50:
            break
    else:
        raise ValueError("'cytonorm' found no clusters that hold reference cells from every batch. The batch shift is "
                         "larger than the differences between cell types; remove it with 'limma' or 'ratio' first.")
    obs = pd.DataFrame({"batch": b, "reference": np.where(ref, "ref", "other"),
                        "file_name": [f"{v}_{'ref' if r else 'cells'}" for v, r in zip(b, ref)]},
                       index=[str(i) for i in range(len(x))])
    table = anndata.AnnData(obs=obs, var=pd.DataFrame(index=names), layers={"compensated": x.copy()})
    with contextlib.redirect_stdout(io.StringIO()):
        c = cytonormpy.CytoNorm()
        c.run_anndata_setup(table, channels=names)
        c.add_clusterer(cytonormpy.KMeans(n_clusters=k, random_state=0, n_init=10))
        c.run_clustering(test_cluster_cv=False)
        c.calculate_quantiles()
        c.calculate_splines(goal="batch_mean")
        for files in (~ref, ref):
            f = obs[files].drop_duplicates("file_name")
            if len(f):
                c.normalize_data(file_names=list(f.file_name), batches=list(f.batch), n_jobs=1)
    return np.asarray(table.layers["cyto_normalized"], float), k


@CORRECT_METHODS.add("neuroharmonize", "ComBat with smooth effects of numeric covariates such as age (neuroHarmonize)")
def _run_neuroharmonize(s, seed=0):
    return _neuroharmonize(s.x, s.batch, s.cov, seed)


@CORRECT_METHODS.add("cytonorm", "Cytometry: align marker quantiles within cell clusters, using shared reference samples "
                     "(CytoNorm)")
def _run_cytonorm(s, clusters=10):
    y, found = _cytonorm(s.x, s.batch, s.references("cytonorm"), clusters=clusters)
    s.notes.append(f"Markers were aligned within {found} cell clusters.")
    return y
