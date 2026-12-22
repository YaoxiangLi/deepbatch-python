# Changelog

## 0.4.0 (unreleased)

- `detect`: one call for 12 detection methods, now for any number of batches.
- `correct`: one call for 10 corrections, with automatic choice and a refusal when batch and biology
  cannot be separated.
- `shrink`: experimental correction that leaves data without a batch effect nearly unchanged.
- `compare_methods`: scores corrections on samples not used to estimate them.
- `report`: self-contained HTML report. Plot functions are in `deepbatch.plots`.
- `list_methods`: searchable method list shared with the R package, including planned methods.
- Readers for plain tables, MaxQuant, DIA-NN, MS-DIAL, featureCounts, AnnData and MuData.
- `prepare`: presets for RNA-seq, ATAC-seq, scRNA-seq, scATAC-seq, proteomics, metabolomics,
  methylation, microarray and microbiome data, recording each step and every imputed value.
- `correct_counts` (ComBat-seq) and `integrate` (Harmony, Scanorama), with a warning when batches stay separated.
- `serrf` (experimental): random-forest QC correction, reimplemented from the publication; less precise than the original tool so far.
- `integrate(method="scvi")`, `read_10x_h5`, and `merge_peaks` for scATAC runs with different peaks.
- `auto` now leaves data uncorrected when batch shifts are no larger than their own error.
- Variable genes are chosen within batches.
- The `singlecell` extra now installs integration tools; scIB metrics moved to `scib`.
- Licence: Artistic-2.0.
