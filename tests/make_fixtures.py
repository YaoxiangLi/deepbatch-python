"""Write shared inputs and Python results that the R package must reproduce."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import deepbatch as db

out = Path(sys.argv[1])
d = db.simulate({"batches": 3, "confounding": 0.4, "features": 25, "subjects_per_batch": 16}, seed=8).observed
x = d.matrix.round(6)
obs = d.obs[["batch", "group", "reference", "order"]].assign(
    sample=[f"m{i // 2}" for i in range(len(d.obs))], run=range(len(d.obs)))
x.to_csv(out / "x.csv")
obs.to_csv(out / "obs.csv")
det = db.detect(x, obs, protected="group", methods="all", permutations=99, order="run")
keep = det.table[~det.table.metric.str.endswith("p_value") & ~det.table.metric.isin(
    ["dense_p", "sparse_p", "omnibus_p", "permanova_p"])]
(out / "detect.json").write_text(json.dumps([dict(method=r.method, metric=r.metric, value=r.value)
                                             for r in keep.itertuples()], indent=1))
det.features["icc"].to_csv(out / "icc.csv")
db.detection.change_points(x, obs.run).to_csv(out / "jumps.csv")
det.features["feature_f"].to_csv(out / "feature_f.csv")
for m in ("limma", "combat", "ratio", "shrink", "center_mean", "center_median", "zscore", "quantile"):
    db.correct(x, obs, method=m, protected="group").matrix.to_csv(out / f"correct_{m}.csv")
half = pd.Series([i % 2 == 0 for i in range(len(x))], index=x.index)
db.compare._fit_apply("combat", x[half], obs[half], x[~half], obs[~half], ["group"]).to_csv(out / "split_combat.csv")
wide = db.simulate({"batches": 3, "effect": "scale", "strength": 2.0, "features": 40, "confounding": 0.4},
                   seed=8).observed
wide.matrix.round(6).to_csv(out / "wide_x.csv")
wide.obs[["batch", "group"]].to_csv(out / "wide_obs.csv")
db.correct(wide.matrix.round(6), wide.obs, method="shrink", protected="group").matrix.to_csv(out / "wide_shrink.csv")
db.correct(x, obs, method="ruvg", controls=list(x.columns[:10])).matrix.to_csv(out / "correct_ruvg.csv")

# Reader examples: small invented files that follow each tool's export layout.
(out / "maxquant.txt").write_text("\n".join("\t".join(r) for r in [
    ["Protein IDs", "Majority protein IDs", "Gene names", "LFQ intensity A1", "LFQ intensity B1", "Reverse",
     "Potential contaminant", "Only identified by site"],
    ["P1;P2", "P1;P2", "GA", "1000", "0", "", "", ""], ["P3", "P3", "GB", "2000", "4000", "", "", ""],
    ["REV__P4", "REV__P4", "", "5", "5", "+", "", ""], ["CON__P5", "CON__P5", "", "5", "5", "", "+", ""],
    ["P6", "P6", "GC", "5", "5", "", "", "+"]]) + "\n")
(out / "diann.tsv").write_text("\n".join("\t".join(r) for r in [
    ["Protein.Group", "Protein.Names", "Genes", "First.Protein.Description", "C:\\data\\A1.raw", "/data/B1.mzML"],
    ["P1", "N1", "GA", "first", "1000.5", ""], ["P3", "N3", "GB", "second", "2000", "4000"]]) + "\n")
(out / "msdial.txt").write_text("\n".join("\t".join(r) for r in [
    ["", "", "Class", "QC", "case", "control", "case", "NA"], ["", "", "File type", "QC", "Sample", "Sample", "Average", "Stdev"],
    ["", "", "Injection order", "1", "2", "3", "NA", "NA"], ["", "", "Batch ID", "1", "1", "2", "NA", "NA"],
    ["Alignment ID", "Average Mz", "Metabolite name", "Q1", "S1", "S2", "case", "case"],
    ["0", "100.1", "Unknown", "10", "20", "0", "15", "2"], ["1", "200.2", "PC 34:1", "11", "21", "31", "15", "2"]]) + "\n")

# Preset inputs and results.
r = np.random.default_rng(4)
n, p = 40, 60
rows, cols = [f"s{i}" for i in range(n)], [f"f{i}" for i in range(p)]
meta = pd.DataFrame({"batch": np.repeat(["A", "B"], n // 2)}, index=rows)
counts = pd.DataFrame(r.poisson(r.gamma(0.7, 8, p) * r.lognormal(0, 0.4, (n, 1))), index=rows, columns=cols)
inten = pd.DataFrame(np.round(2 ** r.normal(15, 2, (n, p)), 3), index=rows, columns=cols)
inten = inten.mask(r.random((n, p)) < np.linspace(0, 0.35, p), 0)
beta = pd.DataFrame(np.round(r.beta(0.6, 0.6, (n, p)), 5), index=rows, columns=cols)
meta.to_csv(out / "prep_obs.csv")
for name, frame, kinds in (("counts", counts, ("rnaseq", "scrna", "scatac", "microbiome")),
                           ("intensity", inten, ("proteomics", "metabolomics")), ("beta", beta, ("methylation",))):
    frame.to_csv(out / f"prep_{name}.csv")
    for kind in kinds:
        q = db.prepare(frame, meta, kind, components=5)
        q.matrix.to_csv(out / f"prep_out_{kind}.csv")
        if q.embedding is not None:
            q.embedding.to_csv(out / f"prep_emb_{kind}.csv")
q = db.prepare(counts, meta, "scrna", components=5, variable_features=30)
q.embedding.to_csv(out / "prep_emb_variable.csv")
(out / "prep_variable.txt").write_text("\n".join(q.matrix.columns) + "\n")
r = np.random.default_rng(6)
n, p = 40, 300
hid = pd.DataFrame({"batch": np.arange(n) % 4 // 2, "group": np.arange(n) % 2}, index=[f"s{i}" for i in range(n)]).astype(str)
z = r.normal(0, 1, (n, p)) + np.outer(np.arange(n) % 2, r.normal(0, 1.5, p) * (r.random(p) < 0.2))
z = pd.DataFrame(z + np.outer(r.normal(size=n), r.normal(0, 1.5, p) * (r.random(p) < 0.5)), index=hid.index).round(5)
z.columns = [f"f{i}" for i in range(p)]
z.to_csv(out / "sva_x.csv")
hid.to_csv(out / "sva_obs.csv")
db.correct(z, hid, method="sva", protected="group").matrix.to_csv(out / "correct_sva.csv")
db.correct(z, hid, method="eigenms", protected="group").matrix.to_csv(out / "correct_eigenms.csv")
run = obs.assign(order=obs.sort_values(["batch", "order"]).assign(i=range(len(obs))).i)
run.to_csv(out / "obs_run.csv")
db.correct(x, run, method="waveica", protected="group").matrix.to_csv(out / "correct_waveica.csv")
db.correct(x, obs, method="qc_drift").matrix.to_csv(out / "correct_qc_drift.csv")
