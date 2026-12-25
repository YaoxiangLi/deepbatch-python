# ATAC-seq: blood cells from several donors

Corces and others (2016) counted open chromatin in blood cells of healthy donors (GSE74912). Here the donor is the
batch and the cell type is the biology. The count table has 66 MB and is downloaded once.

```python
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

import deepbatch as db
from deepbatch import plots

file = Path.home() / ".cache/deepbatch/GSE74912_ATACseq_All_Counts.txt.gz"
if not file.exists():
    file.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE74nnn/GSE74912/suppl/" + file.name, file)
raw = pd.read_csv(file, sep="\t", nrows=60000)
raw.index = raw.Chr + ":" + raw.Start.astype(str) + "-" + raw.End.astype(str)
raw = raw.filter(regex="^Donor")
parts = raw.columns.str.extract(r"Donor(\d+)-([A-Za-z0-9]+)-")
obs = pd.DataFrame({"batch": "donor" + parts[0].to_numpy(), "group": parts[1].to_numpy()}, raw.columns)
obs.groupby(["batch", "group"]).size().unstack(fill_value=0)
```

```
group      1A  1B  2A  2B  3A  4A  ...  GMP  HSC  MEP  MPP  NK  Nkcell
batch                              ...                                
donor1022   0   0   0   0   0   0  ...    0    0    0    0   0       1
donor2596   0   0   0   0   0   0  ...    1    2    1    2   1       1
donor4983   0   0   0   0   0   0  ...    0    0    0    0   0       1
donor5483   0   0   0   0   0   0  ...    0    0    0    0   1       1
donor6926   0   0   0   0   0   0  ...    0    0    0    0   0       0
donor7256   1   1   1   1   1   1  ...    0    0    0    0   0       0

[6 rows x 25 columns]
```

Some donors gave only a few cell types. Keep the donors with four or more samples, and the cell types that at least two
of them gave: a cell type seen in one donor cannot tell the two apart.

```python
obs = obs[obs.batch.map(obs.batch.value_counts()) >= 4]
obs = obs[obs.groupby("group").batch.transform("nunique") >= 2]
ready = db.prepare(raw[obs.index].T, obs, "atac")
print(*ready.steps, sep="\n")
design = db.check_design(ready.obs.batch, ready.obs[["group"]])
print(design.status, *design.messages)
db.design_efficiency(ready.obs).sort_values("efficiency").head(3)
```

```
At least 1 CPM in 4 samples: kept 59978 of 60000 features.
Log2 counts per million with a depth-scaled prior count of 2.
Not constant: kept 59978 of 59978 features.
partial Batch is associated with a protected covariate; keep it in the model.
                      efficiency  ...                                            meaning
comparison                        ...                                                   
CLP - Bcell             0.730510  ...  Batch costs some precision: 33 samples count l...
Erythroblast - Bcell    0.773952  ...  Batch costs some precision: 33 samples count l...
CLP - CD8               0.774476  ...  Batch costs some precision: 33 samples count l...

[3 rows x 3 columns]
```

The table names the comparisons that suffer most from the uneven design.

## Detect and correct

```python
found = db.detect(ready.matrix, ready.obs, protected="group", permutations=199)
print(found.table[found.table.method.isin(["adaptive", "variance", "feature_f"])][["method", "metric", "value"]].round(4))
result = db.correct(ready.matrix, ready.obs, protected="group")
print(result.method, "-", *result.warnings)
plots.plot_variance(ready.matrix, ready.obs, "batch", ["group"], result.matrix)
```

![The table names the comparisons that suffer most from the uneven design.](../figures/atac1.png)

```
       method                          metric   value
0    adaptive                        dense_r2  0.2274
1    adaptive                       sparse_r2  0.9605
2    adaptive                    permanova_r2  0.2296
3    adaptive                     permanova_F  1.6392
4    adaptive                         dense_p  0.0050
5    adaptive                        sparse_p  0.0050
6    adaptive                       omnibus_p  0.0050
7    adaptive                     permanova_p  0.0050
8    variance               batch_share_total  0.1320
9    variance           batch_share_remaining  0.2296
10   variance  adjusted_batch_share_remaining  0.0895
20  feature_f              features_below_q05  0.0173
shrink - Batch is associated with a protected covariate; keep it in the model. The estimated batch shifts are no larger than their own error, so the batch effect may be too weak to matter. 'shrink' removes only what stands out from the noise. If samples differ in known ways, such as material or tissue, protect those columns too: undeclared differences count as noise and can hide a batch effect.
```

Cell type explains most of the variation, as it should, and the correction leaves it in place. The map below shows
cell types that lie together from all donors.

```python
plots.plot_pca(ready.matrix, ready.obs.batch, result.matrix, title="donor")
```

![Cell type explains most of the variation, as it should, and the correction leaves it in place. The map below shows](../figures/atac2.png)

## Which regions differ between donors?

Donors differ in their DNA, so some of these regions show biology and not technique. This is why `protected` should
hold everything you want to keep, and why donor is worth keeping in the model instead of removing it when donors are
of interest.

```python
found.features["feature_f"].sort_values("p_value").head(5)
```

```
                          partial_r2           F       p_value          bh_q
chr1:110230186-110230686    0.960530  133.847483  4.188669e-15  2.512280e-10
chr1:38155989-38156489      0.891367   45.129133  2.686646e-10  8.056981e-06
chr1:201028496-201028996    0.859833   33.738822  4.291106e-09  8.579066e-05
chr1:75841676-75842176      0.844222   29.806620  1.348457e-08  2.021944e-04
chr1:120217359-120217859    0.824610   25.858637  4.865422e-08  5.836366e-04
```
