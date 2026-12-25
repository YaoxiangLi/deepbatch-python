# Changelog

## 0.5.1 (2026-12-25)

- **Credit where it is due.** `shrink` applies the idea of `ashr` (Stephens 2017) to batch shifts, and `test_groups` is the mixed
  model of limma (Smyth, Michaud and Scott 2005). Version 0.5.0 called `shrink` our own method. `cite_methods("shrink")` now
  gives the paper. No result changes.
- The benchmark scripts are in `benchmarks/`, and the first pilots are gone.

## 0.5.0 (2026-12-24)

- **`correct` now picks `shrink` instead of ComBat.** It passed four rules that were set before a new benchmark ran on 1,000
  simulated studies and 14 public datasets. `method="combat"` gives the results of earlier versions.
- **`shrink` gives other results than before.** It judges every feature against its own noise, learns how many features have a
  batch effect, and works with batches of a single sample.
- `test_groups`: which features differ between two groups, tested on the original data with batch as a random effect.
- `drift`: removes drift along the run order without QC samples, and refuses when the drift could be biology.
- `correct` warns about batch shifts too small to matter on the scale of each feature, so a few noisy features no longer
  decide, and mentions `drift` when the run order is known.
- `suggest_methods` rests on the new benchmark.
- The R package does not have these changes yet.

## 0.4.1 (2026-12-23)

- The licences of code from other projects are in `NOTICE`.
- `prepare` computes only the components it returns for more than 1,000 cells and features, which is much faster.
- `detect` warns that `feature_scale` is often wrong with fewer than ten samples in a batch.
- Benchmarks of the detection methods, of single-cell integration, and of corrections that need controls or standards.

## 0.4.0 (2026-12-22)

- `detect`: one call for 17 detection methods, now for any number of batches.
- `correct`: one call for 18 corrections, with automatic choice and a refusal when batch and biology
  cannot be separated.
- `shrink`: experimental correction of batch shifts and spread that leaves data without a batch effect nearly
  unchanged.
- `compare_methods`: scores corrections on samples not used to estimate them.
- `report`: self-contained HTML report. Plot functions are in `deepbatch.plots`.
- New detection methods: a classifier tested on unseen samples, hidden factors, jumps along the run order,
  replicate ICC and Quartet-style signal-to-noise.
- 15 more plots: UMAP, t-SNE and PCoA maps, scree, heatmap, dendrogram, missing values, mean and variance, MA,
  QQ, forest, single features, control chart, drift, RSD, replicate agreement, and batch removal against biology.
  The report uses those that fit the data.
- `ruv3` (RUV-III) learns what to remove from samples that were measured again in other batches, and `ruvseq` now runs in
  Python with the same counts as RUVSeq.
- Guides in `docs/`: which method to use, a page for every method, why ComBat is the default, and tutorials on public data.
- `combat` says how many features it left alone, because they have the same value in all samples of some batch.
- `prepare` takes the name of the batch column. A `reference` column about something else, such as a genome, no longer
  stops `correct` and `report`, and blank subjects or replicates no longer count as one.
- A `deepbatch` command: `report`, `detect`, `correct` and `methods`.
- Study planning: `plan_batches`, `design_efficiency`, `group_power` and `plot_layout`.
- Detection: ANOSIM, MMD and native PVCA in `detect`; `missing_by_batch`, `outlier_samples`, `count_batch_tests` and `plot_pvca`. Reports name
  unusual samples and say when values are missing more often in some batches.
- Internal standards: `standard_mean`, `nomis`, `ccmn` and `bmis`, checked against crmn and the published B-MIS example.
- Violins, ridgelines, NMDS maps, a check of ComBat's priors, group differences before against after correction, an
  interactive map (`plot_interactive`) and `plots.save`, which writes figures in the sizes that journals ask for.
- Figures for benchmarks: a table of dots (`plot_scoreboard`), ranks over datasets, scores with confidence intervals,
  robustness, and a map for every method. `rank_scores` gives the ranks behind them.
- `list_methods`: searchable method list shared with the R package. It names the paper behind each method and says
  when the method suits and when to avoid it. 'absent' marks methods that are not available in Python.
- `suggest_methods` lists the corrections that suit a study and can run now, with the reason and the evidence for each.
  `cite_methods` gives references as text or BibTeX, and reports cite the methods they used.
- Readers for plain tables, MaxQuant, DIA-NN, MS-DIAL, featureCounts, AnnData and MuData.
- `prepare`: presets for RNA-seq, ATAC-seq, scRNA-seq, scATAC-seq, proteomics, metabolomics,
  methylation, microarray and microbiome data, recording each step and every imputed value.
- `correct_counts` (ComBat-seq) and `integrate` (Harmony, Scanorama), with a warning when batches stay separated.
- `serrf`: random-forest QC correction after SERRF. `qc_spline` and `sva`: native versions checked against pmp and sva.
- `waveica`, `eigenms` and `qc_rfsc`: native versions checked against WaveICA, ProteoMM and statTarget.
- `neuroharmonize`: ComBat with smooth effects of covariates such as age. `combat` gives the same result as neuroCombat.
- `combat` can adjust to a reference batch, correct shifts only and use nonparametric priors. New: `recombat` for
  covariates that overlap with each other or with batch, and `longcombat` for repeated samples of the same subjects.
- `cytonorm` for cytometry and `batch_balanced_neighbors` (BBKNN) for single cells.
- `cycombine`, a native version checked against cyCombine, and a `cytometry` preset with the inverse hyperbolic sine.
- `conqur` (ConQuR) for microbiome counts and `percentile` normalisation for case-control studies.
- `integrate(method="scvi")`, `read_10x_h5`, and `merge_peaks` for scATAC runs with different peaks.
- `integrate(method="scanvi")`: scVI guided by known cell types; some cells may be unlabelled. scVI now trains silently.
- `integrate(method="liger")` through pyliger.
- Readers for FragPipe, Spectronaut, Proteome Discoverer, Skyline, MSstats, MZmine, XCMS, Progenesis, STAR, HTSeq,
  Salmon, 10x folders, BIOM, QIIME 2 exports and FCS files. All readers take gzip files and decimal commas, and those
  for tables also take Excel files.
- `auto` now uses ComBat, which had the lowest error of the established methods in a benchmark whose rules were
  fixed beforehand. It warns when batch shifts are no larger than their own error.
- `correct` and `report` take the settings of each method, shown by `list_methods`, and accept your own function as
  the method.
- Reference columns may hold True/False, 1/0 or the words as text; anything else is refused.
- Variable genes are chosen within batches.
- The `singlecell` extra now installs integration tools; scIB metrics moved to `scib`.
- Licence: Artistic-2.0.
