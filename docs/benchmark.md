# Benchmarks

Which methods work, and when? We tested 51 of them in four benchmarks: 18 that find batch effects and 33 that
remove them. The rules of each benchmark were written down before it ran, and they stand at the top of its script in
`examples/`. One rule was changed after a first run, and [that section](#single-cells) says so.

- [Finding a batch effect](#finding-a-batch-effect)
- [Removing it: why ComBat is the default](#removing-it-why-combat-is-the-default)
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

## Removing it: why ComBat is the default

We wanted a default with evidence behind it, so a rule was set before the deciding run: a new method becomes the default
only if it is no worse than the best established one on simulated *and* on real data. A method that fails counts as no
correction.

![Each row is a method and each column a test. Dark is good.](figures/benchmark.png)

The average error, relative to leaving the data alone (1 is no gain, lower is better):

| Method | Simulated | Held-out real | Both |
|---|---|---|---|
| ComBat | 0.61 | 0.48 | **0.54** |
| shrink (ours) | **0.55** | 0.58 | 0.57 |
| limma | 0.72 | 0.50 | 0.60 |
| z-scores | 0.93 | 0.64 | 0.77 |
| centring on the mean | 0.87 | 0.68 | 0.77 |
| SVA | 0.87 | 0.91 | 0.89 |
| centring on the median | 0.96 | 0.87 | 0.91 |
| EigenMS | 0.87 | 1.06 | 0.96 |
| quantile normalisation | 1.20 | 1.25 | 1.22 |

Our own method, `shrink`, was better on simulated data and worse on real data, so it did not pass and ComBat became the
default. `shrink` stays as an option. It changes data without a batch effect least, by 1% to 4% of the spread between
samples, against 6% to 11% for ComBat.

Methods that need QC samples and a run order were compared among themselves, because most studies have neither.

### When does correction help?

![Error of each method as the study changes. Below the dashed line, correction helps.](figures/benchmark_robustness.png)

A weak batch effect is the hardest case: there, most methods do more harm than good, and only `shrink` and ComBat still
help. More samples per batch help every method that works. When batch and biology are strongly related, centring, z-scores, SVA
and EigenMS become worse than no correction.

### Three datasets added later

After the default was chosen we added blood cells measured by ATAC-seq (33 samples, 5 donors) and two microbiome studies,
of the gut (549 samples, 5 studies) and of digesters (75 samples, 5 runs). They played no part in the choice.

- **Microbiome.** On log-ratios, ComBat, `shrink`, limma and centring all lowered the error, to 0.74 to 0.89 of what it
  was. ConQuR, which works on the counts, raised it to 1.26 and 1.44. It also rewrites the zeros, which this score, based
  on log-ratios, punishes.
- **ATAC-seq.** The question was whether the same cell type from two donors ends up close together, without telling the
  methods the cell types. Quantile normalisation was clearly best here (0.34, against 0.80 for ComBat), although it did
  badly elsewhere. It is one small dataset, so take it as a hint to try both.

### Ranks

![Ranks of the methods over 15 tests](figures/benchmark_ranks.png)

Each dot is one of the 15 tests behind the choice: a kind of simulated batch effect, or a score on a real dataset. Ranks
ignore how large the differences are. By ranks alone, `shrink` and ComBat are about equal. We looked at ranks after the
decision, so they played no part in it.

### Time

![Seconds for one correction](figures/benchmark_time.png)

Most corrections take less than a second. `qc_rfsc` and WaveICA take seconds, and SERRF about 13 minutes for 1,000 features
on one core. Fewer trees and more processor cores make it faster: `trees=20, jobs=4`.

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
- BBKNN is missing because it gives a graph and no coordinates, and scMerge because it needs stable genes that are not among
  the 2,000.

## What this cannot tell you

- The default rests on five bulk datasets, of RNA-seq, proteomics and metabolomics. The order of ComBat, `shrink` and limma
  could change with five others, and on a single dataset any of them can win. In the [RNA-seq tutorial](tutorials/rnaseq.md)
  it is limma.
- There is no methylation, imaging, cytometry or spatial data here.
- Not every method ran. Missing are the bulk methods of the R package only, and methods for repeated visits, imaging and
  cytometry. ComBat, limma and the other methods in both packages ran in Python; our tests hold both to the same numbers.
- Simulated data follow our idea of a batch effect.

So use the default to start, and `compare_methods` to check it on your own data.

## Repeat it

| Benchmark | Script | Results |
|---|---|---|
| Finding | `detection_benchmark.py` | `detection_benchmark_results.csv` |
| Removing | `correction_benchmark.py`, `decide_default.py` | `correction_benchmark_results.csv`, `correction_benchmark_more.csv` |
| Controls and standards | `helper_benchmark.py` | `helper_benchmark_results.csv` |
| Single cells | `cell_benchmark.py`, `cell_benchmark.R` | `cell_benchmark_results.csv` |

All are in `examples/`. `benchmark_tables.py` turns raw results into these tables, and `python docs/build.py benchmark`
draws the figures from them.
