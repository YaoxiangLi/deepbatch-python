# Single-cell RNA-seq: one blood sample, two versions of the chemistry

10x Genomics measured blood cells of one healthy donor with version 2 and version 3 of its kit. The same cells should
look the same in both. Two files of 4 and 5 MB are downloaded once. This needs `pip install "deepbatch[singlecell,h5,maps]"`.

```python
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

import deepbatch as db
from deepbatch import plots

folder = Path.home() / ".cache/deepbatch/pbmc1k"
folder.mkdir(parents=True, exist_ok=True)
runs = {}
for version in ("v2", "v3"):
    file = folder / f"pbmc_1k_{version}_filtered_feature_bc_matrix.h5"
    if not file.exists():
        url = f"https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_1k_{version}/{file.name}"
        file.write_bytes(urlopen(Request(url, headers={"User-Agent": "tutorial-download"})).read())
    runs[version] = db.read_10x_h5(file)
    print(version, runs[version].matrix.shape)
```

```
v2 (996, 33538)
v3 (1222, 33538)
```

## Prepare

Cells keep the name of their run, so that names stay unique. The preset normalises to counts per 10,000, takes the
log, picks variable genes and computes principal components.

```python
shared = runs["v2"].matrix.columns.intersection(runs["v3"].matrix.columns)
tables = [r.matrix[shared].rename(index=lambda c, v=v: f"{v}:{c}") for v, r in runs.items()]
counts = pd.concat([pd.DataFrame(np.asarray(t), t.index, t.columns) for t in tables])
obs = pd.DataFrame({"batch": counts.index.str[:2]}, counts.index)
cells = db.prepare(counts, obs, "scrna")
print(*cells.steps, sep="\n")
```

```
Detected in at least 3 cells: kept 15918 of 33538 features.
Natural log of counts per 10,000, plus one.
Most variable features within batches: kept 2000 of 15918 features.
30 components.
Not constant: kept 2000 of 2000 features.
```

## Integrate

Harmony moves the cells in the space of the principal components. LISI counts how many batches a cell finds among its
neighbours: 1 means its own batch only, and with two batches of similar size the best is close to 2.

```python
fixed = db.integrate(cells.embedding, cells.obs, method="harmony")
share = cells.obs.batch.value_counts(normalize=True)
print("before", round(db.lisi(cells.embedding, cells.obs.batch).median(), 2),
      " after", round(db.lisi(fixed, cells.obs.batch).median(), 2), " best possible", round(1 / (share ** 2).sum(), 2))
plots.plot_embedding(cells.embedding, cells.obs.batch, fixed, title="chemistry")
```

![Integrate](../figures/scrna1.png)

```
before 1.0  after 1.84  best possible 1.98
```

## Is the biology still there?

Mixing alone proves little, since a method that destroys everything also mixes batches. Marker genes help: T cells
have CD3D, monocytes LYZ and B cells MS4A1. Each cell gets the marker with the highest value, and the three types should
stay apart after integration.

```python
names = runs["v3"].features.name
markers = {"T cell": "CD3D", "Monocyte": "LYZ", "B cell": "MS4A1"}
level = pd.DataFrame({k: np.log1p(1e4 * counts[names.index[names == g][0]] / counts.sum(axis=1)) for k, g in markers.items()})
level = level / level.quantile(0.99)
label = level.idxmax(axis=1).where(level.max(axis=1) > 0.3, "other").rename("cell type")
print(label.value_counts())
print("silhouette by cell type: before", round(db.silhouette(cells.embedding, label).mean(), 3),
      " after", round(db.silhouette(fixed, label).mean(), 3))
plots.plot_embedding(cells.embedding, label, fixed, title="cell type")
```

![Is the biology still there?](../figures/scrna2.png)

```
cell type
T cell      843
Monocyte    709
other       358
B cell      308
Name: count, dtype: int64
silhouette by cell type: before 0.301  after 0.348
```

Use the integrated embedding for clustering and maps. For differences between conditions, sum the counts of each cell
type and sample and treat them like RNA-seq, with batch in the model.
