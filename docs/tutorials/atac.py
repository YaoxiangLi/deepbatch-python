# %%
# # ATAC-seq: blood cells from several donors
#
# Corces and others (2016) counted open chromatin in blood cells of healthy donors (GSE74912). Here the donor is the
# batch and the cell type is the biology. The count table has 66 MB and is downloaded once.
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
# %%
# Some donors gave only a few cell types. Keep the donors with four or more samples, and the cell types that at least two
# of them gave: a cell type seen in one donor cannot tell the two apart.
obs = obs[obs.batch.map(obs.batch.value_counts()) >= 4]
obs = obs[obs.groupby("group").batch.transform("nunique") >= 2]
ready = db.prepare(raw[obs.index].T, obs, "atac")
print(*ready.steps, sep="\n")
design = db.check_design(ready.obs.batch, ready.obs[["group"]])
print(design.status, *design.messages)
db.design_efficiency(ready.obs).sort_values("efficiency").head(3)
# %%
# The table names the comparisons that suffer most from the uneven design.
#
# ## Detect and correct
found = db.detect(ready.matrix, ready.obs, protected="group", permutations=199)
print(found.table[found.table.method.isin(["adaptive", "variance", "feature_f"])][["method", "metric", "value"]].round(4))
result = db.correct(ready.matrix, ready.obs, protected="group")
print(result.method, "-", *result.warnings)
plots.plot_variance(ready.matrix, ready.obs, "batch", ["group"], result.matrix)
# %%
# Cell type explains most of the variation, as it should, and the correction leaves it in place. The map below shows
# cell types that lie together from all donors.
plots.plot_pca(ready.matrix, ready.obs.batch, result.matrix, title="donor")
# %%
# ## Which regions differ between donors?
#
# Donors differ in their DNA, so some of these regions show biology and not technique. This is why `protected` should
# hold everything you want to keep, and why donor is worth keeping in the model instead of removing it when donors are
# of interest.
found.features["feature_f"].sort_values("p_value").head(5)
