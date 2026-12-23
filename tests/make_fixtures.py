"""Write shared inputs and Python results that the R package must reproduce."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import deepbatch as db
from test_combat import COVARIATES, OVERLAP, repeated
from test_detection_more import gaps, study as shifted
from test_microbiome import table as microbiome
from test_ruv import study as replicated
from test_standards import study as with_standards

out = Path(sys.argv[1])
d = db.simulate({"batches": 3, "confounding": 0.4, "features": 25, "subjects_per_batch": 16}, seed=8).observed
x = d.matrix.round(6)
obs = d.obs[["batch", "group", "reference", "order"]].assign(
    sample=[f"m{i // 2}" for i in range(len(d.obs))], run=range(len(d.obs)))
first = x, obs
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
                           ("intensity", inten, ("proteomics", "metabolomics", "cytometry")),
                           ("beta", beta, ("methylation",))):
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

# Advice for many kinds of study, as the rules give it before methods that one language lacks are left out.
from deepbatch import suggest  # noqa: E402

place = np.arange(36) % 12
plain = pd.DataFrame({"batch": np.repeat(["A", "B", "C"], 12), "group": np.where(place % 2, "x", "y")})
tied = plain.assign(group=np.repeat(["x", "y", "y"], 12))
whole = plain.assign(order=np.arange(36))
rich = whole.assign(reference=place < 9, age=place + 20.5, sample=[f"m{i // 2}" for i in range(36)])
unknown = plain.assign(sample=[None, None] + [f"m{i}" for i in range(34)])
met = [f"m{i}" if i < 2 else None if i < 4 else f"s{j}" for j, i in enumerate(place)]
cells = pd.DataFrame({"batch": np.repeat(["A", "B"], 101), "group": ["x", "y"] * 101})
bulk = [t for t in (*db.registry.DATA_TYPES, "generic") if t not in suggest.CELLS]
studies = [(rich, ["group", "age"], bulk), (plain, ["group"], bulk), (plain, [], ["rnaseq", "microbiome"]),
           (plain.assign(group=np.where(place < np.repeat([3, 6, 9], 12), "x", "y")), ["group"], ["methylation"]),
           (rich, ["group"], ["metabolomics", "proteomics", "rnaseq"]), (unknown, ["group"], ["rnaseq"]),
           (rich.assign(age=place % 10), ["group", "age"], ["imaging"]),
           (whole.assign(reference=place < 3), ["group"], ["metabolomics", "proteomics"]),
           (plain.assign(reference=place < 4, order=place), ["group"], ["metabolomics", "proteomics"]),
           (tied.assign(reference=place < 8, order=place), ["group"], ["metabolomics", "rnaseq"]),
           (tied.assign(sample=met), ["group"], ["proteomics"]), (plain.assign(order="a"), ["group"], ["proteomics"]),
           *[(whole.iloc[[*range(a), *range(12, 12 + b), *range(24, 24 + c)]], ["group"], ["methylation", "metabolomics"])
             for a, b, c in ((5, 1, 6), (2, 4, 0), (4, 4, 0), (5, 7, 0))],
           *[(cells.assign(reference=np.arange(202) % 101 < k), ["group"], suggest.CELLS) for k in (99, 100)],
           (cells.assign(group=cells.batch), ["group"], suggest.CELLS), (cells, [], ["scrna", "cytometry"])]
known = {m["id"]: m for m in db.registry._shipped("methods.json")}
lines = []
for number, (table, protected, kinds) in enumerate(studies):
    controls = ["f1"] if number in (0, 5) else None
    s = suggest._facts(table, "batch", protected, "reference", "order", "sample", controls)
    columns = {c: [None if pd.isna(v) else v for v in table[c].tolist()] for c in table}
    for kind in kinds:
        rules = (suggest._cell_rules if kind in suggest.CELLS else suggest._bulk_rules)(kind, s)
        lines.append(json.dumps(dict(
            data=kind, obs=columns, protected=protected, controls=bool(controls),
            rules=[[i, why, evidence or "", suggest._caution(kind, known[i], s)] for i, why, evidence in rules],
            hints=list(suggest._hints(table, kind, s, "reference", "order"))), ensure_ascii=False))
(out / "advice.json").write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8")

# The ComBat family, on the data for which the Python tests quote the results of the original tools.
x, _, obs = repeated()
x.to_csv(out / "combat_x.csv")
obs.to_csv(out / "combat_obs.csv")
reference, mean, nonparametric = dict(reference_batch="y"), dict(mean_only=True), dict(parametric=False)
settings = dict(default={}, reference=reference, mean=mean, nonparametric=nonparametric,
                all={**reference, **mean, **nonparametric})
for method, protected, runs in (("combat", COVARIATES, settings), ("longcombat", COVARIATES, dict(default={})),
                                ("recombat", OVERLAP, {**settings, "penalty": dict(penalty=.5)})):
    pd.concat({k: db.correct(x, obs, method=method, protected=protected, **v).matrix for k, v in runs.items()},
              names=["setting", "sample"]).round(8).to_csv(out / f"settings_{method}.csv")

# Invented cells in awkward clusters, with the values that cyCombine 0.3.0 gave for them.
file = Path(__file__).parent / "data" / "cycombine.csv"
(out / file.name).write_text(file.read_text())
cells = pd.read_csv(file, index_col=0)
db.correct(cells.filter(regex="^m"), cells, method="cycombine", protected=["group", "age"],
           clusters="cluster").matrix.to_csv(out / "correct_cycombine.csv")

# Microbiome methods, on the invented counts for which the Python tests quote ConQuR's results.
x, obs, *_ = microbiome()
pd.concat([obs, x], axis=1).to_csv(out / "microbiome.csv")
for name, protected in (("conqur", ["group", "age"]), ("conqur_plain", [])):
    db.correct_counts(x, obs, method="conqur", protected=protected, reference_batch="y").to_csv(out / f"counts_{name}.csv")
db.correct(x.div(x.sum(axis=1), axis=0), obs, method="percentile", group="group", control="a",
           spread_zeros=False).matrix.to_csv(out / "correct_percentile.csv")

# Results of the readers on the files in tests/data/readers, which the R package has in inst/extdata.
ex = Path(__file__).parent / "data/readers"
q2 = ex / "qiime2"
read = {
    "excel": db.read_table(ex / "table.xlsx", sheet="Data"),
    "fragpipe": db.read_fragpipe(ex / "fragpipe.tsv"),
    "fragpipe_counts": db.read_fragpipe(ex / "fragpipe.tsv", quantity="Spectral Count"),
    "spectronaut": db.read_spectronaut(ex / "spectronaut.tsv"),
    "proteome_discoverer": db.read_proteome_discoverer(ex / "proteome_discoverer.txt"),
    "proteome_discoverer_excel": db.read_proteome_discoverer(ex / "proteome_discoverer.xlsx",
                                                             quantity="Abundances (Normalized)"),
    "skyline": db.read_skyline(ex / "skyline.csv"),
    "skyline_molecules": db.read_skyline(ex / "skyline_molecules.csv"),
    "msstats": db.read_skyline(ex / "msstats.csv"),
    "mzmine": db.read_mzmine(ex / "mzmine.csv"),
    "mzmine_modular": db.read_mzmine(ex / "mzmine_modular.csv", quantity="height"),
    "xcms": db.read_xcms(ex / "xcms.csv"),
    "progenesis": db.read_progenesis(ex / "progenesis.csv"),
    "featurecounts": db.read_featurecounts(ex / "featurecounts.txt"),
    "star": db.read_star(ex / "star", strand="reverse"),
    "htseq": db.read_htseq(ex / "htseq"),
    "salmon": db.read_salmon(ex / "salmon"),
    "salmon_genes": db.read_salmon(ex / "salmon", ex / "salmon/tx2gene.csv"),
    "tenx_h5": db.read_10x_h5(ex / "tenx.h5"),
    "tenx_folder": db.read_10x_mtx(ex / "tenx_multiome", feature_type="Gene Expression"),
    "tenx_atac": db.read_10x_mtx(ex / "tenx_atac"),
    "biom_json": db.read_biom(ex / "table_json.biom"),
    "biom_hdf5": db.read_biom(ex / "table_hdf5.biom"),
    "qiime2": db.read_biom(q2 / "feature-table.tsv", taxonomy=q2 / "taxonomy.tsv", metadata=q2 / "metadata.tsv"),
}
values = lambda v: json.loads(v.to_json(orient="values", double_precision=15))
(out / "readers.json").write_text(json.dumps({name: {
    "samples": list(s.matrix.index), "features": list(s.matrix.columns), "x": values(s.matrix.T),
    "obs": {c: values(s.obs[c]) for c in s.obs}, "info": {c: values(s.features[c]) for c in s.features},
} for name, s in read.items()}, indent=1) + "\n")

x, obs = first
# Numbers behind the plots: maps, the check of ComBat's priors, group differences, density curves and hover text.
from scipy.spatial.distance import cdist  # noqa: E402
from deepbatch import _plots_bench as bench, _plots_more as more, plots  # noqa: E402
from deepbatch.compare import _long  # noqa: E402
far = {"": cdist(x, x), "bray_": cdist(2 ** x, 2 ** x, "braycurtis")}
maps = {f"{k}{axis}": v for k, d in far.items() for axis, v in zip("xy", more._nmds(d, plots._pcoa(d)[0])[0].T)}
pd.DataFrame(maps, index=x.index).to_csv(out / "plot_nmds.csv")
levels, shift, spread = more._combat_estimates(x, obs, "batch", ["group"])
dots = [ax.collections[0].get_offsets()[:, 0] for ax in plots.plot_combat_prior(x, obs, "batch", "group", target=levels[1]).axes[1::2]]
pd.DataFrame({"shift": shift[1], "spread": spread[1], "expected_shift": dots[0], "expected_spread": dots[1]},
             index=x.columns).to_csv(out / "plot_prior.csv")
means = db.correct(x, obs, method="center_mean").matrix
now = more._difference(means, obs, "group", [], "control", "case")
pd.concat({name: more._contrast_table(more._difference(x, obs, "group", cov, "control", "case"), now) for name, cov in (
    ("Batch ignored", []), ("Batch in the model", ["batch"]))}, names=["set", "feature"]).to_csv(out / "plot_contrast.csv")
shapes = {k: [v[obs.batch == b].to_numpy().ravel() for b in levels] for k, v in (("before", x), ("after", means))}
curves = pd.DataFrame({f"{k}{i + 1}": more._curve(v, np.linspace(v.min(), v.max(), 256))
                       for k, row in shapes.items() for i, v in enumerate(row)})
(curves / curves.to_numpy().max()).to_csv(out / "plot_violin.csv", index=False)
seen = obs[["batch", "group", "order", "sample"]].assign(dose=x.iloc[:, 0].where(x.iloc[:, 0] > 0) / 7)
seen.assign(text=more._hover(seen, list(seen))).to_csv(out / "plot_hover.csv")
scores = pd.DataFrame([(m, c, k, round(((i + 2) * (j + 3) * (k + 1)) % 11 / 7 + i / 9, 6)) for i, m in enumerate(
    ("none", "limma", "ComBat", "ratio")) for j, c in enumerate(("error", "kept", "seconds")) for k in range(5)
    if (i, j, k) not in ((3, 0, 1), (3, 2, 4))], columns=["method", "criterion", "dataset", "value"])
scores.to_csv(out / "bench.csv", index=False)
low = ["error", "seconds"]
ranks, scaled = db.rank_scores(scores, lower=low), bench._scaled(_long(scores), low)[1]
ranks.set_axis([f"dataset {k}" for k in ranks], axis=1).join(scaled).to_csv(out / "bench_scores.csv")

# The RUV family.
x, _, obs = replicated()
x = x.round(6)
x.to_csv(out / "ruv_x.csv")
obs.to_csv(out / "ruv_obs.csv")
db.correct(x, obs, method="ruv3", replicates="person", controls=list(x)[30:]).matrix.to_csv(out / "ruv_ruv3.csv")
db.correct(x, obs.assign(reference=obs.person == "p0"), method="ruv3", k=1).matrix.to_csv(out / "ruv_reference.csv")
for name, column in (("g", None), ("s", "person")):
    db.correct_counts((2 ** x).round(), obs, method="ruvseq", controls=list(x)[30:], replicates=column, k=2).to_csv(
        out / f"ruv_counts_{name}.csv")

# Internal standards.
x, _, obs, standards = with_standards()
x = x.round(6)
x.to_csv(out / "standards_x.csv")
obs.to_csv(out / "standards_obs.csv")
for m in ("standard_mean", "nomis", "ccmn", "bmis"):
    db.correct(x, obs, method=m, protected="group", standards=standards).matrix.to_csv(out / f"standards_{m}.csv")

# Variance components, missing values and unusual samples.
x, obs = shifted()
raw = gaps(x, obs)
x.iloc[3] += 3
raw.to_csv(out / "gaps_x.csv", na_rep="NA")
x.to_csv(out / "shifted_x.csv")
obs.to_csv(out / "shifted_obs.csv")
db.pvca(x, obs, protected="group").to_csv(out / "shifted_pvca.csv")
db.missing_by_batch(raw, obs, protected="group", permutations=9).features.to_csv(out / "gaps_features.csv")
db.outlier_samples(raw, obs, protected="group").to_csv(out / "gaps_unusual.csv")

# Study design.
r = np.random.default_rng(3)
obs = pd.DataFrame({"batch": r.choice(["b1", "b2", "b3"], 30), "group": r.choice(["x", "y", "z"], 30),
                    "age": r.normal(50, 9, 30).round(1)})
obs.to_csv(out / "plan_obs.csv")
db.design_efficiency(obs, protected="age").to_csv(out / "plan_efficiency.csv")
db.design_efficiency(obs, group="age").to_csv(out / "plan_slope.csv")
db.group_power(obs, [0.5, 1], 0.8, protected="age").to_csv(out / "plan_power.csv", index=False)
