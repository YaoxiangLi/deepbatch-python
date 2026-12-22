# DeepBatch

Detect, correct and report batch effects in omics data. Rows are samples and columns are features, on an analysis scale such as log2.

```python
import deepbatch as db

d = db.simulate({"batches": 3, "confounding": 0.4}, seed=1).observed   # or your own DataFrames
print(db.detect(d.matrix, d.obs, protected="group"))
result = db.correct(d.matrix, d.obs, protected="group")
db.report(d.matrix, d.obs, "report.html", protected="group")           # needs deepbatch[plot]
print(db.list_methods("correct", data="proteomics", available=True))
```

From raw data, choose the preset for your field first:

```python
s = db.read_maxquant("proteinGroups.txt").with_obs(metadata)          # also DIA-NN, MS-DIAL, CSV, AnnData
p = db.prepare(s.matrix, s.obs, "proteomics")                         # log2, filtering, imputation
result = db.correct(p.matrix, p.obs, protected="group")
db.report(p.matrix, p.obs, "report.html", protected="group", steps=p.steps)

cells = db.prepare(counts, obs, "scrna")                              # or "scatac"
embedding = db.integrate(cells.embedding, cells.obs, method="harmony")  # needs deepbatch[singlecell]
adjusted = db.correct_counts(counts, obs, protected="group")          # ComBat-seq; needs deepbatch[counts]
```

```python
runs = [db.read_10x_h5(f) for f in ("run1.h5", "run2.h5")]            # scATAC runs with different peaks
shared = db.merge_peaks(runs, names=["run1", "run2"])
```

```python
from deepbatch import plots                                           # each function returns a matplotlib Figure
plots.plot_heatmap(d.matrix, d.obs, "batch", "group", result.matrix).savefig("heatmap.pdf")
plots.plot_embedding(d.matrix, d.obs.batch, result.matrix)            # UMAP, t-SNE, PCoA; needs deepbatch[maps]
plots.plot_control_chart(d.matrix, d.obs, after=result.matrix)        # needs run order and shared QC samples
```

By default, `correct` uses ComBat, the established method with the lowest error in our [benchmark](examples/correction_benchmark.py). It warns when the batch shifts are too small to estimate reliably, and stops when batch and biology are fully confounded and no shared reference samples exist. `list_methods()` also shows methods that are not available in Python, marked 'absent'. An R package with the same methods and matching results is developed alongside this one.

## Run a benchmark

```python
from deepbatch import simulate, benchmark_evaluation, benchmark_correction, catalog, load_dataset

experiment = simulate({"scale": "counts", "effect": "sparse"}, seed=42)
detection = benchmark_evaluation(experiment, protected=["group"])
correction = benchmark_correction(experiment, protected=["group"])
print(correction[["method", "metric", "estimate", "status", "reason"]])

print(catalog()[["id", "assay", "runnable"]])
quartet = load_dataset("quartet-rna")
print(benchmark_correction(quartet, protected=["group"], max_features=500))
```

For user data, construct `Dataset(matrix, obs, scale, coverage=None)`. Use aligned sample IDs, a batch label and a Boolean test column. A subject column groups repeated visits for splitting. The analysis scale is continuous, counts (log2 CPM), intensity (log2 positive values), or methylated (log2 odds using coverage). Calibrate and apply a method directly with `fit_correction(x_train, obs_train, "combat", protected=["group"]).transform(x_test, obs_test)`. Transforms support known batches. The common-reference and QC-drift methods require a Boolean reference column identifying one common material in every batch. QC drift fits local linear trends in numeric injection order, clamps outside the calibration range and requires at least four distinct calibration QC orders per batch. Empirical Bayes ComBat estimates both location and scale on finite features and passes through features constant in a calibration batch. Feature selection uses calibration rows. Missing held-out values can make a method ineligible. All core matrices are in memory.

`simulate` couples observed and batch-free outcomes through the same latent draws. It supports negative-binomial counts, continuous measurements and binomial methylated counts with coverage. Parameters control batch number, signal strength, sparsity scenario, scale changes, drift, dropout, group imbalance and repeated visits. Count dropout models technical zeros. Continuous dropout produces missing observations. Protected covariates and eligibility assumptions remain the analyst's responsibility.

`python examples/paired_benchmarks.py` writes per-run results for 360 simulation runs and three real datasets. The study selects up to 500 features on calibration variance for the real benchmarks. Install `deepbatch[datasets]` for the SERRF workbook. CellBench needs base Rscript on PATH (or set RSCRIPT for the example). Downloads use pinned author repositories, SHA-256 checks and a local cache. See each catalog source for reuse terms. Other catalog entries document candidate designs for separate accession-specific preprocessing.

Report simulation counterfactual RMSE alongside residual same-material disagreement and biological contrast error. On real data the contrast endpoint measures change from a held-out, within-batch contrast between the first two sorted material labels. Additive offsets preserve this contrast by construction. CellBench compares matched mixture and input mass. SERRF scores its 12 separate validation injections. Absolute biological recovery cannot be established from these endpoints. Batch-level t intervals are descriptive, especially with two protocols or a shared estimated center. Compare calibrated detection across independent simulation seeds. Repeated visits require a suitable independent unit for inference.

The combined [benchmark report](examples/figures/deepbatch-benchmarks.pdf) includes the earlier mainstream evaluation comparison, method selection guidance, paired simulations and real-data correction results.

## Install locally

From this directory, run `python -m pip install .`. Python 3.10+ is required.

## Measure, correct, and estimate contrast distortion

```python
import numpy as np
import pandas as pd
from deepbatch import fit_batch

rng = np.random.default_rng(42)
samples = pd.Index([f"s{i}" for i in range(12)])
group = pd.Series(["control"] * 6 + ["case"] * 6, index=samples, name="group")
batch = pd.Series(list("AAAABB") + list("AABBBB"), index=samples)
data = pd.DataFrame(rng.normal(size=(12, 3)), index=samples, columns=["f1", "f2", "f3"])
data["f1"] += 0.8 * batch.eq("B") + 0.5 * group.eq("case")

fit = fit_batch(data, batch, protected=group.to_frame())
print(fit.global_scores)
print(fit.features.partial_r2.describe())
print(fit.features.join(fit.batch_contrast("B", "A")).sort_values("partial_r2", ascending=False))
print(fit.contrast_distortion(group, case="case", control="control"))
adjusted = fit.correct(data, batch)
```

The model includes an intercept, protected covariates, and fixed batch effects. Encode categorical covariates as strings or pandas categories. Numeric covariates enter as continuous predictors. Metadata aligns by sample ID. A rank-deficient design raises an error. The condition number and residual degrees of freedom are available on the fit. Use numeric covariate scales appropriate for interpreting the condition number.

- `batch_share_total` divides the additional sum of squares for batch by the total centered sum of squares across features. `batch_share_remaining` uses the residual sum of squares after protecting biology as its denominator. Feature scaling affects both global scores.
- `partial_r2` and its degrees-of-freedom-adjusted counterpart describe individual features. Undefined fractions are NaN. Adjusted estimates can be negative.
- `adjusted_batch_share_remaining` compares the pooled residual mean squares of the full and protected models. Negative values are retained. All three global scores pool sums of squares across the supplied features. Features with more variation carry more weight. For equal scale across features, standardize explicitly before fitting and interpret contrasts on that standardized scale.
- `batch_contrast("B", "A")` returns the adjusted B-minus-A difference, standard error and pointwise t interval for each feature. On log2 intensities, an estimate of 1 represents a twofold difference. The model assumes an additive common shift across biological groups. Intervals assume independent samples and approximately Gaussian, equal-variance residuals within each feature. In study samples, a difference conditional on measured biology can still reflect unmeasured biology.
- `correct` subtracts fitted batch shifts centered at the training sample-weighted mean. It accepts new samples from known batches with the same ordered feature panel. Correction returns analysis-scale data. Use the original measurements and an appropriate joint model for downstream inference.
- `contrast_distortion` predicts the signed batch contribution to a case-minus-control arithmetic mean difference on the analysis scale. Include the group in the protected design. Its pointwise t intervals assume independent, homoscedastic Gaussian errors per feature, fixed group allocations, and a common additive batch effect. They do not account for selecting a correction on these same observations.

## Other assays and study designs

### Evaluation methods

| Scientific question | Python interface | Interpretation |
|---|---|---|
| Does a candidate batch partition align with the measurements? | `guided_pca(data, batch)` | First guided-to-unguided PC variance ratio and a Monte Carlo permutation p-value. Requires exchangeable samples. The native implementation centers the data and uses unscaled batch indicators. |
| Which features differ after protecting biology? | `feature_batch_tests(data, batch, protected)` | Partial F test across observed batches for each feature, with Benjamini–Hochberg adjustment across testable features. Assumes independent Gaussian observations with constant residual variance per feature. |
| How much variation in a PCA representation is associated with batch? | `pc_batch_share(data, batch, protected, retain=0.9)` | Reports the retained fraction and component count alongside raw and adjusted fixed-effects shares in that subspace. With all PCs and batch as sole predictor the total share gives the ordinary variance-weighted PCR score. |
| Is there global batch separation or unequal spread? | `r_evaluation(data, batch, method="permanova", protected=metadata)` or `method="permdisp"` | Upstream vegan marginal Euclidean PERMANOVA and spatial-median PERMDISP with small-sample adjustment. PERMDISP takes unadjusted groups. Optional `blocks=` restricts exchanges to the specified blocks when valid for the design. |
| How much variance is associated with random factors? | `r_evaluation(..., method="pvca", protected=factors)` or `method="variancePartition"` | Upstream Bioconductor PVCA uses internal VSN, categorical factors and retained-PC attribution. Supply intensities suitable for VSN. variancePartition returns per-feature fractions on the supplied scale. Encode categorical covariates as strings/categories and quantitative covariates as numeric for variancePartition. |
| Are samples separated or QCs imprecise? | `silhouette(data, labels)`, `qc_metrics(references, study)` | Per-sample ordinary silhouette; feature-level QC RSD and D-ratio from classical sample SDs. QC RSD requires intensities on a ratio scale. Use comparable sample material for interpreting technical dispersion. |
| Does an integrated single-cell embedding mix batches and preserve biology? | `single_cell_evaluation(adata, batch_key="batch", label_key="cell_type", embeddings=["integrated"])` | Runs the upstream scIB-metrics Benchmarker. Includes local batch mixing (iLISI, kBET), graph connectivity, PCR comparison, label silhouette, cLISI and clustering agreement (ARI/NMI). Results retain upstream score transformations; across-embedding min–max scaling is disabled. Pass a pre-integration embedding with `pre_integrated_embedding_obsm_key=` when available. |

Use `python -m pip install ".[scib]"` for the scIB-metrics interface. Its dependency set uses the UMAP version tested with the graph metrics. For the R interface, install R and the packages for the desired methods. In R, use `install.packages("vegan")` or `BiocManager::install(c("pvca", "variancePartition"))`. Supply `rscript=` when Rscript is outside PATH. Backend warnings are available in the returned DataFrame's `attrs["diagnostics"]`.

Method references: [guided PCA](https://academic.oup.com/bioinformatics/article/29/22/2877/313226), [PERMANOVA](https://vegandevs.github.io/vegan/reference/adonis.html), [PERMDISP](https://vegandevs.github.io/vegan/reference/betadisper.html), [PVCA](https://bioconductor.org/packages/pvca), [variancePartition](https://bioconductor.org/packages/variancePartition), [scIB-metrics](https://scib-metrics.readthedocs.io/en/stable/api.html).

### Experimental estimators and benchmarks

For independent samples in two observed batches, `adaptive_location_test(data, batch, strata=group)` combines a sum and a maximum of squared within-stratum batch correlations to detect widespread and localized intensity shifts. Use categorical strata within which batch assignments are exchangeable, with both batches observed in each stratum. The function returns the two component p-values and a permutation-calibrated `omnibus_p` for the joint screen. Use a prespecified effect estimator such as `fit_batch` to quantify shifts and intervals on the relevant assay scale. The permutation test assumes exchangeability of the joint measurements under the null; unequal residual distributions can invalidate a mean-only interpretation.

Run `python examples/adaptive_detection.py` to reproduce the [two-batch pilot](examples/adaptive_detection_results.csv). Its 95% Wilson intervals quantify simulation uncertainty under the specific data-generating designs.

- `pc_batch_share(data, batch, protected, clip_mad=3)` clips each feature at its median ±3 scaled median absolute deviations before PCA. This experimental GVA variant uses adjusted fixed-effects shares in the retained representation. Its benchmark asks how well that representation estimates a known clean full-space target under outliers.
- `reference_contrast(data, batch, references, reference_batch, target="B", baseline="A", protected=metadata)` reports study-only, reference-mean, reference-median and inverse-variance-combined estimates of the signed B-minus-A shift. The combined estimate assumes independent study and reference errors and a transferable technical shift. Estimated weights are feature-specific. This is an experimental use of standard inverse-variance weighting.
- Run `python examples/evaluation_suite.py` for clean, contaminated, mismatched-reference and null simulations. Add `--exports <export-directory>` to resample whole, standardized within-export reference residuals with a known injected shift. Run `python examples/evaluation_suite.py --detection` for an independent detection benchmark. Each scenario uses 200 simulation replicates with seed 2026. Compare RMSE within a target only. Monte Carlo SEs describe simulation uncertainty.

Full results: [estimation RMSE](examples/evaluation_results.csv) and [detection rates](examples/detection_results.csv). In the contamination scenario the clipped PC score reduced RMSE for clean variance share from 0.119 to 0.073 relative to ordinary retained PCs. In clean data, full-space adjusted regression achieved 0.011 versus 0.028 for clipped PCs. Combining reference and study shifts improved clean-data RMSE from 0.256 to 0.221, but reference mismatch increased it from 0.259 to 0.328. These scenarios support conditional method choices.

### Assay inputs

| Input | Function and scope |
|---|---|
| Metabolomics or proteomics | Supply consistently transformed intensities, e.g. log2. Use an explicit detection mask with `detection_rates(mask, batch)` to quantify missing detections separately. |
| RNA, ATAC-seq or histone peak counts | Use `log_cpm(counts, library_size=totals)` for a log-scale exploratory analysis. Count columns must represent the same genes or regions for every sample. Total-count scaling assumes comparable composition. |
| Methylation | `methylation_log_odds(methylated, coverage)` computes log2 odds with a pseudocount. Zero coverage remains missing. Filter on coverage and use a common observed panel for the matrix fit. The fit gives observations equal weight. |
| ATAC or histone peak intervals | `peak_jaccard(left, right)` reports base-pair overlap divided by union on a common genome build using BED-style DataFrames. Compare technical replicates to study peak reproducibility. |
| Shared references across batches | `reference_correct(data, batch, references, reference_batch)` uses offsets from a common material independently of biological labels. `reference_dispersion(references, reference_batch)` estimates the root sum of feature variances in each batch. Use separate reference replicates to evaluate correction. |

The matrix fit requires finite dense data. This release provides transformed-scale diagnostics for count and methylation assays. Native count likelihoods, coverage-weighted models, subject random effects, drift correction and sparse single-cell matrices are outside this version's implemented scope.

## Reproduce the pilot

### Batch magnitude

Run `python examples/batch_magnitude.py` for a CSV of bias, RMSE, pointwise interval coverage, sparse-feature recovery and Monte Carlo standard errors. Each scenario has 200 independent simulations. Known truth uses the variance of the injected shifts after removing the true within-group means, on a population sampled uniformly over the designed rows with unit noise variance per feature. The total denominator includes biological signal, technical signal, their covariance and noise. The remaining denominator includes unique technical signal and noise.

The [recorded results](examples/batch_magnitude_results.csv) cover 32 scenarios (seed 2026). With 120 samples, 100 features, 80% of cases and 20% of controls in batch B, and zero true batch shift, raw remaining-share bias was 0.00846 (Monte Carlo SE 0.000086). Adjusted bias was −0.000013 (SE 0.000087). In the same design with five shifted features, ranking by partial R² recovered 98.5% of them among the top five (SE 0.37 percentage points). At 40 samples, recovery fell to 68.5% (SE 1.24 points). These simulations use independent Gaussian errors and additive shifts.

Run `python examples/batch_magnitude.py --scaling` for median fit time over three runs and peak traced allocations during fitting. On the development machine with one BLAS thread, 200 × 100, 1,000 × 100, 1,000 × 1,000 and 2,000 × 2,000 matrices took 0.002, 0.003, 0.015 and 0.071 seconds and peaked at 0.55, 2.48, 23.11 and 91.94 MiB, respectively. Tracing starts after input creation and excludes untraced native memory.

### Contrast distortion

Run `python examples/benchmark.py` after installation. It simulates paired clean and batch-affected matrices, holds the biology and noise fixed, varies batch imbalance, and scores predicted distortion and corrected group differences against the hidden clean contrast. In this particular additive fit the last two estimation errors have the same magnitude by construction. This pilot exercises the estimator under its assumptions. Independent reference materials and additional noise models are needed to evaluate transfer across assays.

Run `python -m unittest discover -s tests -v` to check numerical and input-handling behavior.

