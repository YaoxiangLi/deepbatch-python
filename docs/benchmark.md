# Why ComBat is the default

We wanted a default with evidence behind it, so the rules were written down before the deciding run: every method gets
the same data, a method that fails counts as no correction, and a new method becomes the default only if it is no worse
than the best established one on simulated *and* on real data.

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

## Ranks

![Ranks of the methods over 15 tests](figures/benchmark_ranks.png)

Each dot is one test: a kind of simulated batch effect, or a score on a real dataset. Ranks ignore how large the
differences are. By ranks alone, `shrink` and ComBat are about equal. We looked at ranks after the decision, so they
played no part in it.

## What this cannot tell you

- The real data are five bulk datasets, of RNA-seq, proteomics and metabolomics. There is no ATAC-seq, methylation,
  microbiome or single-cell data among them.
- Five datasets are few. The order of ComBat, `shrink` and limma could change with five others, and on a single dataset
  any of them can win. In the [RNA-seq tutorial](tutorials/rnaseq.md) it is limma.
- Only the Python versions ran. The R versions give the same numbers in our tests.
- Simulated data follow our idea of a batch effect.

So use the default to start, and `compare_methods` to check it on your own data.

To repeat the benchmark, see `examples/correction_benchmark.py` and `examples/decide_default.py`. All values are in
`examples/correction_benchmark_results.csv`.
