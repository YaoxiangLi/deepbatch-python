# Which method should I use?

![Questions about the study, and the methods that follow from the answers](figures/choosing.png)

Most studies need no choice: `correct(x, obs, protected="group")` picks a method and says why. To see what fits yours,
ask `suggest_methods(obs, "proteomics", protected="group")`. It reads the sample table, leaves out what cannot run, and
gives the reason for each method.

## Before you correct

1. **Is there a batch effect?** Run `detect`. If it finds little, correcting adds noise.
2. **Can it be removed?** Run `check_design`. If all cases are in one batch and all controls in another, the difference
   between them may be batch or biology, and no method can tell. Only samples that were measured in both batches help.
3. **Is something else wrong?** `outlier_samples` finds samples unlike the rest of their batch, and `missing_by_batch`
   tells whether gaps follow the batch.

## By kind of data

| Data | Preset | Start with | Also consider |
|---|---|---|---|
| RNA-seq, ATAC-seq | `rnaseq`, `atac` | `shrink` | `ruv3` with repeated samples; `combat_seq` or `ruvseq` if you need counts |
| Proteomics | `proteomics` | `shrink`; `drift` if values drift along the run | `ratio` with a shared reference in every batch |
| Metabolomics, lipidomics | `metabolomics` | `shrink`; `drift`, `serrf` or `qc_drift` if values drift along the run | `bmis` or `ccmn` with internal standards |
| Methylation, microarray | `methylation`, `microarray` | `shrink` | `ruvg` with control probes |
| Microbiome | `microbiome` | `shrink` | `conqur` on counts, `percentile` for cases and controls |
| Single-cell RNA and ATAC | `scrna`, `scatac` | `harmony` | `scvi` for large data |
| Cytometry | `cytometry` | `cycombine` | |

`shrink` is the [default](benchmark.md#removing-it-why-shrink-is-the-default). It equals ComBat on most real datasets, does
less harm when there is little to correct, and also works with batches of one or two samples. Our benchmark covers all rows but
cytometry, where the advice rests on the papers behind the methods, and holds only one small ATAC-seq dataset of bulk samples.

## After you correct

- `compare_methods` scores methods on samples that they have not seen. Look at both columns: a method that removes all
  of the batch effect and half of the biology is no good.
- Check something that the method did not use: QC samples kept aside, repeated samples, or a difference you know.
- To find features that differ between groups, go back to the uncorrected data: `test_groups(x, obs, "group")` keeps batch in
  the model. A t-test on corrected values gives [too many false positives](benchmark.md#testing-for-group-differences).
- No test can repair a run order that follows the groups. If all controls were measured before all cases, drift looks like a
  difference between them.
