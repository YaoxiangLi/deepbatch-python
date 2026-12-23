"""Benchmark of single-cell integration on public datasets with known cell types.

Steps, each with the folder that holds DATASET/data.h5ad (figshare.com/articles/dataset/12420968):
  python cell_benchmark.py prepare FOLDER DATASET         writes counts, labels and the shared preparation
  python cell_benchmark.py METHOD FOLDER DATASET          writes the embedding of one method
  Rscript cell_benchmark.R METHOD FOLDER DATASET          the same for the methods of the R package
  python cell_benchmark.py score FOLDER DATASET           needs scib-metrics; writes scores.csv
  python cell_benchmark.py maps FOLDER DATASET            writes a UMAP map of every embedding

Rules, set before the first run: every method gets the same cells and the same 2,000 variable genes, or the 20,000 peaks
open in most cells, runs once with its default settings and gives at most 30 components. Nobody is told the cell types,
except scANVI, which is made for that and is marked. Scores are those of scib-metrics; the total weighs biology 60% and
batch removal 40%, as in Luecken et al. 2022.
One change was made after a first run: most methods had been given only the 2,000 peaks open in most cells. Nearly all
cell types share those, which was unfair, so the ATAC part was run again with 20,000 peaks for every method.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {"pancreas": ("tech", "celltype"), "immune": ("batch", "final_annotation"), "atac": ("batchname", "final_cell_label")}
CELLS = 12000


def prepare(folder, name):
    import anndata
    import scipy.io
    import scipy.sparse as sp

    import deepbatch as db
    a = anndata.read_h5ad(folder / "data.h5ad")
    obs = a.obs[list(LABELS[name])].astype(str).set_axis(["batch", "cell_type"], axis=1)
    rng = np.random.default_rng(0)
    keep = np.sort(rng.permutation(len(obs))[:CELLS])
    counts, obs = sp.csr_matrix(a.layers["counts"][keep]), obs.iloc[keep]
    counts.data = np.round(counts.data)
    seen = np.asarray((counts > 0).sum(axis=0)).ravel()
    # Peaks open in very few cells are left out, to fit in memory.
    genes = np.flatnonzero(seen >= 10) if name != "atac" else np.sort(np.argsort(-seen, kind="stable")[:20000])
    data = pd.DataFrame(counts[:, genes].toarray().astype(np.float32), obs.index, a.var_names[genes].astype(str))
    ready = db.prepare(data, obs, "scatac" if name == "atac" else "scrna")
    chosen = data.columns if name == "atac" else ready.matrix.columns
    ready.matrix.to_pickle(folder / "log.pkl")
    data[chosen].to_pickle(folder / "counts.pkl")
    ready.embedding.to_pickle(folder / "embedding.pkl")
    obs.to_csv(folder / "obs.csv")
    for label, table in (("counts", data[chosen]), ("log", pd.read_pickle(folder / "log.pkl"))):
        scipy.io.mmwrite(folder / f"{label}.mtx", sp.csc_matrix(table.to_numpy().T))
        pd.Series(table.columns).to_csv(folder / f"{label}_features.csv", index=False)
    ready.embedding.to_csv(folder / "embedding.csv")
    print(name, data.shape, ready.steps, obs.batch.nunique(), "batches", obs.cell_type.nunique(), "types")


def principal(y, depth=None):
    """Thirty principal components. For peaks, the first is left out if it follows the depth, as the preset does."""
    from sklearn.decomposition import PCA
    z = PCA(31, svd_solver="randomized", random_state=0).fit_transform(np.asarray(y, float))
    follows = depth is not None and abs(np.corrcoef(z[:, 0], depth)[0, 1]) > 0.5
    return z[:, 1:] if follows else z[:, :30]


def method(name, folder):
    import deepbatch as db
    obs = pd.read_csv(folder / "obs.csv", index_col=0)
    load = lambda what: pd.read_pickle(folder / f"{what}.pkl")
    data = load("embedding" if name in ("none", "harmony") else "counts" if name in ("scvi", "scanvi", "liger") else "log")
    start = time.perf_counter()
    if name == "none":
        z = data
    elif name in ("combat", "limma", "shrink"):
        depth = np.log(load("counts").sum(axis=1)) if folder.name == "atac" else None
        z = principal(db.correct(data, obs, method=name).matrix, depth)
    else:
        z = db.integrate(data, obs, method=name, **({"cell_type": "cell_type"} if name == "scanvi" else {}))
    save(folder, name, np.asarray(z), time.perf_counter() - start)


def save(folder, name, z, seconds):
    (folder / "out").mkdir(exist_ok=True)
    np.savetxt(folder / "out" / f"{name}.csv.gz", z, delimiter=",", fmt="%.6g")
    (folder / "out" / f"{name}.json").write_text(json.dumps({"seconds": seconds}))
    print(name, z.shape, round(seconds), "s")


def maps(folder):
    import umap
    points = {f.name.split(".")[0]: umap.UMAP(random_state=0).fit_transform(np.loadtxt(f, delimiter=","))
              for f in sorted((folder / "out").glob("*.csv.gz"))}
    pd.to_pickle(points, folder / "maps.pkl")


def score(folder):
    import anndata
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
    obs = pd.read_csv(folder / "obs.csv", index_col=0)
    before = pd.read_csv(folder / "embedding.csv", index_col=0).to_numpy()
    a = anndata.AnnData(np.zeros((len(obs), 1), np.float32), obs=obs.astype("category"))
    names = sorted(f.name.split(".")[0] for f in (folder / "out").glob("*.csv.gz"))
    for n in names:
        a.obsm[n] = np.loadtxt(folder / "out" / f"{n}.csv.gz", delimiter=",")
    bench = Benchmarker(a, "batch", "cell_type", names, bio_conservation_metrics=BioConservation(),
                        batch_correction_metrics=BatchCorrection(), pre_integrated_embedding_obsm_key="before", n_jobs=4)
    a.obsm["before"] = before
    bench.benchmark()
    t = bench.get_results(min_max_scale=False)
    kind = t.loc["Metric Type"]
    t = t.drop("Metric Type").astype(float).rename_axis("method").reset_index().melt("method", var_name="metric")
    t["type"] = t.metric.map(kind)
    t.to_csv(folder / "scores.csv", index=False)
    print(t[t.type == "Aggregate score"].pivot(index="method", columns="metric", values="value").round(3).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    what, folder, dataset = sys.argv[1], Path(sys.argv[2]) / sys.argv[3], sys.argv[3]
    steps = {"prepare": lambda: prepare(folder, dataset), "score": lambda: score(folder), "maps": lambda: maps(folder)}
    steps.get(what, lambda: method(what, folder))()
