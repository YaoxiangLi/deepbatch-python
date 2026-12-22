"""Write shared inputs and Python results that the R package must reproduce."""
import json
from pathlib import Path
import sys

import deepbatch as db

out = Path(sys.argv[1])
d = db.simulate({"batches": 3, "confounding": 0.4, "features": 25, "subjects_per_batch": 16}, seed=8).observed
x = d.matrix.round(6)
obs = d.obs[["batch", "group", "reference", "order"]]
x.to_csv(out / "x.csv")
obs.to_csv(out / "obs.csv")
det = db.detect(x, obs, protected="group", methods="all", permutations=9)
keep = det.table[~det.table.metric.str.endswith("p_value") & ~det.table.metric.isin(
    ["dense_p", "sparse_p", "omnibus_p", "permanova_p"])]
(out / "detect.json").write_text(json.dumps([dict(method=r.method, metric=r.metric, value=r.value)
                                             for r in keep.itertuples()], indent=1))
det.features["feature_f"].to_csv(out / "feature_f.csv")
for m in ("limma", "combat", "ratio", "shrink", "center_mean", "center_median", "zscore", "quantile"):
    db.correct(x, obs, method=m, protected="group").matrix.to_csv(out / f"correct_{m}.csv")
db.correct(x, obs, method="ruvg", controls=list(x.columns[:10])).matrix.to_csv(out / "correct_ruvg.csv")
