# %%
# # Metabolomics: drift in a long run
#
# The authors of SERRF published 268 lipids measured in 1,299 injections of blood plasma, in four batches. A pooled QC
# sample was injected again and again along the run, and a second pooled sample ("validate") was kept to check the
# result. The file is downloaded once.
import pandas as pd

import deepbatch as db
from deepbatch import plots

lipids = db.load_dataset("serrf")
print(lipids.matrix.shape)
print(lipids.obs.groupby(["batch", "type"]).size().unstack())
ready = db.prepare(lipids.matrix, lipids.obs, "metabolomics")
x, obs = ready.matrix, ready.obs
print(*ready.steps, sep="\n")
# %%
# ## See the drift
#
# The feature shown is the one whose QC values follow the run order most closely. The grey lines divide the batches.
qc = obs.reference
trend = x[qc].corrwith(obs.order[qc], method="spearman").abs()
worst = trend.idxmax()
plots.plot_drift(x, obs, worst)
# %%
# ## What fits this study?
#
# `suggest_methods` reads the sample table and says which methods the design allows, and why.
db.suggest_methods(obs, "metabolomics").head(8)[["id", "reason"]].to_string(index=False)
# %%
# ## Correct and check with samples the methods did not use
#
# The methods learn from the QC samples, so these cannot judge them fairly. The validation samples can: they are the same
# material each time, and their relative standard deviation (RSD) should be low. SERRF grows a random forest for every
# lipid and batch. 20 trees are enough for a first look; the default of 200 takes much longer. `shrink` and `drift` are not
# told which samples are QC samples.
keep = obs.test
rows = {}
for method, settings in {"none": {}, "shrink": {}, "drift": {}, "qc_drift": {}, "serrf": {"trees": 20, "jobs": 4}}.items():
    fixed = db.correct(x, obs, method=method, **settings).matrix
    rsd = 100 * (2 ** fixed[keep]).std() / (2 ** fixed[keep]).mean()
    rows[method] = {"median RSD of validation samples (%)": rsd.median(), "lipids below 20%": (rsd < 20).mean()}
pd.DataFrame(rows).T.round(2)
# %%
# `shrink`, the default, only knows batches and cannot remove drift within them. `drift` also uses the run order and comes
# close to `qc_drift`, so it helps when a study has no QC samples. With QC samples, SERRF is best here. The next figure shows
# the same lipid after SERRF.
plots.plot_drift(x, obs, worst, after=fixed)
