# Single-cell ATAC-seq: runs with different peaks

Each run of a single-cell ATAC experiment calls its own peaks, so two runs have no common features. Two public runs of
500 blood cells, one with each version of the 10x kit, show how to bring them together. The files have 8 and 12 MB.
This needs `pip install "deepbatch[singlecell,h5,maps]"`.

```python
from pathlib import Path
from urllib.request import Request, urlopen

import deepbatch as db
from deepbatch import plots

folder = Path.home() / ".cache/deepbatch/atac500"
folder.mkdir(parents=True, exist_ok=True)
runs = []
for version in ("v1", "nextgem"):
    file = folder / f"atac_pbmc_500_{version}_filtered_peak_bc_matrix.h5"
    if not file.exists():
        url = f"https://cf.10xgenomics.com/samples/cell-atac/1.2.0/atac_pbmc_500_{version}/{file.name}"
        file.write_bytes(urlopen(Request(url, headers={"User-Agent": "tutorial-download"})).read())
    runs.append(db.read_10x_h5(file))
    print(version, runs[-1].matrix.shape)
```

```
v1 (413, 126180)
nextgem (482, 47843)
```

## One set of peaks

`merge_peaks` joins peaks that overlap and adds up their counts. It is a quick way to share features. Counting the
fragments again in the joint peaks is more exact, if you have the fragment files.

```python
joined = db.merge_peaks(runs, names=["v1", "nextgem"])
print(joined.matrix.shape)
print(joined.obs.batch.value_counts())
```

```
(895, 44396)
batch
nextgem    482
v1         413
Name: count, dtype: int64
```

## Prepare and integrate

The preset uses TF-IDF and latent semantic indexing, the usual choice for such sparse data. It leaves out components
that only follow the number of fragments per cell.

```python
cells = db.prepare(joined.matrix, joined.obs, "scatac")
print(*cells.steps, sep="\n")
fixed = db.integrate(cells.embedding, cells.obs, method="harmony")
share = cells.obs.batch.value_counts(normalize=True)
print("LISI before", round(db.lisi(cells.embedding, cells.obs.batch).median(), 2),
      " after", round(db.lisi(fixed, cells.obs.batch).median(), 2), " best possible", round(1 / (share ** 2).sum(), 2))
plots.plot_embedding(cells.embedding, cells.obs.batch, fixed, title="chemistry")
```

![Prepare and integrate](../figures/scatac1.png)

```
Open in enough cells: kept 44360 of 44396 features.
Binarised, then log TF-IDF with scale factor 10,000.
Dropped the first LSI component (correlation with depth 0.98).
30 components.
Not constant: kept 44360 of 44360 features.
LISI before 1.55  after 1.89  best possible 1.99
```

Check with known marker regions that cell types stay apart, as in the [RNA tutorial](scrna.md). To test which peaks
differ between conditions, go back to the counts and put batch in the model.
