# Benchmarks

Which methods work, and when? We tested 55 of them: 18 that find batch effects and 37 that remove them. The rules of each
benchmark were written down before it ran, and they stand at the top of its script in `benchmarks/`. One rule was changed after
a first run, and [that section](#single-cells) says so.

- [Finding a batch effect](#finding-a-batch-effect)
- [Removing it: why shrink is the default](#removing-it-why-shrink-is-the-default)
- [With control features, standards or replicates](#with-control-features-standards-or-replicates)
- [Single cells](#single-cells)
- [What this cannot tell you](#what-this-cannot-tell-you)

## Finding a batch effect

A good test stays quiet when there is no batch effect. We counted false alarms in 240 simulated datasets without one, and
in real batches that we split into two at random.

![False alarms of each test. The best methods stay left of the dashed line.](figures/detection_alarms.png)

**Uneven groups fool many tests.** When one batch holds more patients than another, the batches differ because of biology.
ANOSIM, energy, MMD and guided PCA cannot tell, and raise a false alarm in 54% to 61% of such datasets. The tests that
take the groups into account, `adaptive`, `feature_f` and `permanova`, stay at 4% to 7%.

**Very small batches fool the spread test.** `feature_scale` raises an alarm in 60% of comparisons without a batch effect
when each batch has four samples, and in 9% with ten. `detect` now says so in its result.

![How well each method tells data with and without a batch effect apart, and how many real batch effects it finds.](figures/detection.png)

Most methods see a shift in all features. Shifts in a few features are harder, and tests of the mean do not see a change in
noise at all: that takes `dispersion`, `lisi` or `knn_rejection`. This is why `detect` runs several methods by default.
Of the tests with few false alarms, `feature_f` and `adaptive` found the most real batch effects.

## Removing it: why shrink is the default

A default needs evidence, so we wrote the rules down before the deciding run. A new method replaces ComBat only if all four hold:

| Rule | Result | |
|---|---|---|
| 1. A lower error than ComBat in simulated studies | 0.72 against 0.97 | passed |
| 2. On real data, error relative to ComBat below 1.05, upper end of the 95% interval | 0.95 (0.89 to 1.02) | passed |
| 3. Changes data without a batch effect by less than 5% of the spread between samples | 4.0% simulated, 3.4% real | passed |
| 4. For no kind of data more than 10% worse than ComBat | at worst 1% worse, on microarrays | passed |

The run used 1,000 simulated studies and [14 public datasets](#the-14-datasets) that no method had seen before. A method that
fails counts as no correction. A second script, written separately in R, gave the same decision from the raw results.

![Each row is a method and each column a test. Dark is good.](figures/benchmark.png)

The average error, relative to leaving the data alone (1 is no gain, lower is better), and how much each method changes data
that have no batch effect:

| Method | Error, simulated | Error, real | Change, simulated | Change, real |
|---|---|---|---|---|
| shrink (ours) | **0.72** | **0.47** | **4%** | **3%** |
| ComBat | 0.97 | 0.49 | 19% | 7% |
| limma | 1.23 | 0.50 | 31% | 12% |
| centring on the mean | 1.18 | 0.53 | 29% | 12% |
| z-scores | 1.31 | 0.53 | 34% | 16% |
| centring on the median | 1.31 | 0.61 | 33% | 15% |
| quantile normalisation | 1.46 | 1.02 | 24% | 31% |
| SVA | 1.65 | 0.85 | 41% | 50% |
| EigenMS | 1.69 | 0.90 | 42% | 56% |

These simulated studies are hard on purpose: many have tiny batches, a weak batch effect, or a shift in a few features only.
That is why most methods do more harm than good in them.

### On real data, shrink and ComBat are level

![Error of shrink and limma relative to ComBat on every real dataset](figures/benchmark_sets.png)

**On 12 of the 14 datasets, `shrink` and ComBat are within 2% of each other.** `shrink` is clearly better on the other two,
because many of their features have one and the same value in a whole batch: 21% in BioHEART and 3% in the growth factor data.
ComBat leaves such features as they are, and `shrink` corrects them. Without the two, the average is 1.00.

So the reasons to prefer `shrink` are the other cases: few affected features, tiny batches, batches of a single sample, and
data without a batch effect.

### When does correction help?

![Error of each method as the study changes. Below the dashed line, correction helps.](figures/benchmark_conditions.png)

- **A very weak batch effect is best left alone.** At a quarter of the noise, `shrink` raises the error by 12% and ComBat
  doubles it. `correct` warns when the shifts are too small to tell from noise.
- **Tiny batches** of 3 to 11 samples: only `shrink` still helps.
- **Biology that nobody declared** is what SVA and EigenMS remove. With much of it, they more than double the error.
- **Repeated samples can get worse.** We counted how many other samples lie closer to a sample than its own repeat in another
  batch. In BioHEART that number rose with every method that corrects batches, by 34% with `shrink` and by 10% with ComBat,
  although the pooled samples agreed better. If you have repeats, check them.

### Testing for group differences

Do not run a t-test on corrected values. `test_groups` works on the original data, with batch in the model. It is the mixed model
of limma (`duplicateCorrelation` followed by `eBayes`) in Python, so the gains below are limma's idea and not ours:

![False positives and real differences found by each kind of test](figures/benchmark_tests.png)

- **`test_groups` keeps its promise of 5% false positives:** 4.8% in simulated studies, and 5.2% in 11 real datasets with
  groups that we invented (3.6% to 7.0%).
- **It finds more** than the usual model with batch as a fixed effect: 44% of the real differences against 40%, and 41%
  against 33% when the groups are very uneven.
- **A t-test after correction does not.** With very uneven groups, false positives rise to 9% after `shrink`, 18% after
  ComBat and 21% after limma.
- **It cannot see drift.** If values drift and the groups were measured one after the other, 17% of its findings among
  unchanged features are false, as many as with the usual model. Only a run order that mixes the groups prevents this.

### Drift without QC samples

`drift` looks for slow patterns that many features share and that follow the run order, removes them, and then runs `shrink`.
Its rules were also set beforehand, and it passed:

| Error relative to `shrink` | |
|---|---|
| Simulated, values drift | 0.84 (0.80 to 0.88) |
| Simulated, no drift | 1.00 |
| BioHEART | 0.74 |
| Sacurine | 0.84 |
| Cell lines, two proteomics sets | 1.00 and 1.02 |

The average over the four real datasets is 0.89, and 0.93 if we leave out the pooled samples, which `drift` sees like all
others. In the two proteomics sets the run order follows the cell lines, so drift and biology cannot be told apart, and `drift`
leaves almost everything in place. On the three datasets with QC samples that we used to develop it, its error was 0.47,
against 0.50 for ComBat, 0.54 for `qc_spline` and 0.55 for `qc_drift`. Data used for development flatter a method, so take
that as a hint only.

### Methods for some kinds of data

The next table compares each method with ComBat and `shrink` on the same studies. These runs came after the decision and
played no part in it.

| Method | Simulated studies | Error | ComBat | shrink | Real datasets | Error | ComBat | shrink |
|---|---|---|---|---|---|---|---|---|
| reComBat | 233 | 0.93 | 0.94 | **0.71** | 14 | **0.45** | 0.47 | **0.45** |
| Harman | 144 | 0.81 | 0.89 | **0.68** | 7 | 0.47 | **0.42** | **0.42** |
| ComBat-seq | 74 | 1.49 | 1.05 | **0.77** | 1 | 0.58 | **0.33** | **0.33** |
| ComBat-ref | 74 | 1.56 | 1.05 | **0.77** | 1 | 0.65 | **0.33** | **0.33** |
| MMUPHin | | | | | 2 | 0.93 | 0.78 | **0.77** |
| ConQuR | | | | | 2 | 1.21 | 0.78 | **0.77** |

- **reComBat** gives the same as ComBat, except that it also corrects features with one value in a whole batch.
- **Harman** needs more features than samples, and refused 40 of 305 studies.
- **ComBat-seq, ComBat-ref and ConQuR** return counts, but we scored them on log values, which does not suit them. Use them
  when the next tool needs counts.
- ComBat-ref is not in deepbatch. Harman and MMUPHin run from the R package.

Two of the metabolomics datasets, BioHEART and sacurine, have pooled QC samples along the run:

| Method | Error |
|---|---|
| `drift` | **0.58** |
| `shrink` | 0.68 |
| SERRF | 0.77 |
| `ratio`, `qc_drift`, `qc_spline` | 0.79 |
| ComBat | 0.95 |

This table leaves out how much the pooled samples vary, because the QC methods learn from these very samples. On them,
`qc_spline` and `qc_drift` were far better in sacurine (0.12 and 0.14, against 0.78 for `shrink`). It takes a second kind of
pooled sample, kept apart, to judge such methods, as in the [metabolomics tutorial](tutorials/metabolomics.md). Two datasets
are few, so compare the methods on your own data.

### Time

![Seconds for one correction](figures/benchmark_time.png)

Most corrections take a fraction of a second. For 100 samples and 20,000 features, `shrink` takes about a second and ComBat
a third of one. For 1,000 features, `qc_rfsc` takes 13 seconds, WaveICA 26, and SERRF 26 minutes on one core. Fewer trees and
more processor cores make SERRF faster: `trees=20, jobs=4`. We measured on a busy computer, so compare the methods with each
other and not with your own times.

### What came before

This was our second attempt. In the first benchmark, on five other datasets, an earlier `shrink` failed: a few very noisy
features could make it miss the batch effect in all others. ComBat became the default, with an error of 0.54 against 0.57. We
then changed `shrink` to judge every feature against its own noise, and tested it on new data. Two findings of the first
round still stand:

- **ATAC-seq:** quantile normalisation was clearly best at bringing the same cell type from different donors together (0.34,
  against 0.80 for ComBat). It is one small dataset, and the method does badly elsewhere.
- **Metabolomics with QC samples:** in two datasets, WaveICA left the least spread between repeated samples, and `ratio` and
  `qc_drift` left more than ComBat.

### The 14 datasets

| Data | Dataset | Samples | Batches | Source |
|---|---|---|---|---|
| Microarray | bladder tumours | 33 | 2 | [bladderbatch](https://bioconductor.org/packages/bladderbatch) |
| | olfactory cells | 28 | 4 | [HarmanData](https://bioconductor.org/packages/HarmanData) |
| | ovarian tumours | 492 | 5 studies | [curatedOvarianData](https://bioconductor.org/packages/curatedOvarianData) |
| RNA-seq | growth factor signals | 89 | 3 | [BatchQC](https://bioconductor.org/packages/BatchQC) |
| | tuberculosis | 282 | 5 studies | [curatedTBData](https://bioconductor.org/packages/curatedTBData) |
| Methylation | sister study | 256 | 6 | [GSE174422](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174422) |
| | ageing | 656 | 9 | [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279) |
| Proteomics | cell lines, DIA | 48 | 2 | [PXD041421](https://www.ebi.ac.uk/pride/archive/projects/PXD041421) |
| | cell lines, DDA | 36 | 2 | [PXD041391](https://www.ebi.ac.uk/pride/archive/projects/PXD041391) |
| Metabolomics | quartet family | 48 | 3 | [OMIX002260](https://ngdc.cncb.ac.cn/omix/release/OMIX002260) |
| | BioHEART | 1,359 | 15 | [BioHEART_metabolomics](https://github.com/SydneyBioX/BioHEART_metabolomics) |
| | sacurine | 210 | 2 | [MTBLS404](https://www.ebi.ac.uk/metabolights/MTBLS404) |
| Microbiome | diabetes | 475 | 3 studies | [curatedMetagenomicData](https://bioconductor.org/packages/curatedMetagenomicData) |
| | bowel disease | 560 | 4 studies | [curatedMetagenomicData](https://bioconductor.org/packages/curatedMetagenomicData) |

Large tables were cut to 2,000 features. Each dataset gives up to four scores: how well a known difference between
groups is found in an uneven part of the samples, whether repeats of a sample lie close together, how much pooled samples
vary, and how well a batch effect that we added ourselves is removed. They are averaged, so every dataset counts once.

## With control features, standards or replicates

Some methods need extra help from the experiment. We simulated studies that offer all of it: a pooled sample measured six
times per batch, six internal standards, and 40 features known not to differ between the groups. ComBat uses none of this
and is the yardstick.

![Error of the methods that use controls, standards or replicates](figures/helpers.png)

- **If whole batches differ,** a pooled sample is all you need: `ratio` is as good as ComBat, and better for the
  difference between groups.
- **If samples also differ within a batch,** for example because of uneven injection volumes, ComBat cannot see it. `nomis`,
  with several internal standards, is then clearly best, followed by the RUV methods.
- **The mean of the standards (`standard_mean`) hardly helps** when several causes act at once, because it has room for
  only one.
- **Counts:** ComBat on log values did slightly better than ComBat-seq. Use ComBat-seq when the next tool needs counts.

The unwanted variation in this simulation comes from three hidden factors, which suits RUV and NOMIS.

## Single cells

Cells need other methods, because each batch holds a different mix of cell types. We used three public datasets with known
cell types: pancreas (9 techniques), immune cells (10 batches) and mouse brain ATAC-seq (3 labs). The scores come from
[scib-metrics](https://github.com/YosefLab/scib-metrics). As in
[Luecken et al. 2022](https://doi.org/10.1038/s41592-021-01336-8), the total is 60% biology kept and 40% batches mixed.

![Scores of each method, averaged over the two RNA datasets. Dark is good.](figures/cells.png)

| Total score, higher is better | Pancreas | Immune cells | Brain ATAC |
|---|---|---|---|
| Seurat (CCA) | **0.77** | 0.65 | |
| Seurat (RPCA) | 0.76 | 0.67 | |
| Harmony | 0.73 | **0.67** | 0.66 |
| LIGER | 0.70 | 0.67 | 0.43 |
| scANVI, told the cell types | 0.68 | 0.67 | **0.66** |
| ComBat | 0.68 | 0.60 | 0.57 |
| scVI | 0.67 | 0.66 | 0.63 |
| limma | 0.66 | 0.61 | 0.54 |
| MNN | 0.65 | 0.63 | |
| Scanorama | 0.62 | 0.61 | 0.49 |
| Signac | | | 0.64 |
| No integration | 0.55 | 0.54 | 0.50 |

![Biology kept against batches mixed. The best methods are at the top right.](figures/cells_tradeoff.png)

- **Harmony is a good first choice.** It was near the top in all three datasets. Seurat was better on the pancreas.
- **On immune cells, the best six methods are within 0.02 of each other.** Do not choose between them on that basis.
- **ComBat and limma mix cells poorly.** They move whole batches, and neighbouring cells still come mostly from the same
  batch. They are made for bulk data.
- **For ATAC-seq,** scANVI, Harmony, Signac and scVI worked. LIGER mixed the labs but lost the cell types.

The maps show the pancreas. In the upper map of each pair, colours should be mixed. In the lower one, they should be apart.

![Maps of the pancreas cells after each method](figures/cells_maps.png)

How it was done:

- Every method got the same 12,000 cells (11,597 for ATAC-seq), and the same 2,000 variable genes or 20,000 peaks. It ran
  once, with its default settings, and gave at most 30 components. Small differences may be chance.
- scANVI is told the cell types that the score then asks about, so it has an advantage.
- The ATAC-seq part was run twice. The first time, most methods got only the 2,000 peaks that are open in most cells, while
  Harmony worked from 20,000. That was unfair, so we gave all methods the same 20,000. The table shows the second run.
- LIGER, MNN, Seurat and Signac ran in R. We give no run times, because the methods ran on different computers.
- We also tried a method of our own for cells, which shrinks the shifts of each group of similar cells. Over three runs on
  each dataset it scored 0.675 on average, against 0.688 for Harmony, so it is not in the package.
- BBKNN is missing because it gives a graph and no coordinates, and scMerge because it needs stable genes that are not among
  the 2,000.

## What this cannot tell you

- On a single dataset, `shrink`, ComBat or limma can win. The first two are so close on real data that other datasets could
  change their order there.
- There is no imaging, cytometry or spatial data here, and only one small ATAC-seq dataset of bulk samples.
- The 14 datasets have now been seen. A later method needs new ones to be judged fairly.
- Not every method ran. Missing are some bulk methods that only the R package has, and methods for repeated visits, imaging
  and cytometry. ComBat, limma and other methods in both packages ran in Python; our tests hold both to the same numbers.
- Simulated data follow our idea of a batch effect.

So use the default to start, and `compare_methods` to check it on your own data.

## Repeat it

| Benchmark | Script | Results |
|---|---|---|
| Finding | `detection_benchmark.py` | `detection_benchmark_results.csv` |
| Removing | `bulk_benchmark.py`, `bulk_decide.py`, `bulk_check.R` | `bulk_benchmark_results.csv` |
| Removing, first round | `correction_benchmark.py`, `decide_default.py` | `correction_benchmark_results.csv`, `correction_benchmark_more.csv` |
| Time | `time_benchmark.py` | `time_benchmark_results.csv` |
| Controls and standards | `helper_benchmark.py` | `helper_benchmark_results.csv` |
| Single cells | `cell_benchmark.py`, `cell_benchmark.R` | `cell_benchmark_results.csv` |

All are in `benchmarks/`. `bulk_tables.py` and `benchmark_tables.py` turn raw results into these tables,
`sealed_data.R` and `sealed_data.py` prepare the 14 datasets, and `python docs/build.py benchmark`
draws the figures from them.
