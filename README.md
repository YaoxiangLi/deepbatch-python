# deepbatch

Find and remove batch effects in any kind of omics data, look at them, and write a report.

- **Detect:** 27 tests and measures, from PERMANOVA and PVCA to classifiers, kBET and single features.
- **Correct:** 38 methods, such as ComBat, limma, RUV, SERRF, WaveICA, internal standards, Harmony and scVI.
- **Look:** 37 kinds of figures, and a report in one HTML file that cites what it used.
- **Plan:** spread samples over batches before you measure, and see what a design can show.
- **Read:** 18 file formats, from MaxQuant to 10x, and presets for ten kinds of data.

There is an [R package](https://github.com/YaoxiangLi/deepbatch) of the same name. Tests hold the methods in both to the same numbers.
Three things are new here and come to R later: ComBat is still its default, its `shrink` is an earlier version, and it has no `drift`
or `test_groups`.

## Install

```sh
pip install "deepbatch[plot]"
```

Python 3.10 or later. Other extras add single methods: `singlecell`, `scvi`, `counts`, `ms`, `maps`, `h5`, `excel`,
`cytometry`, `liger`, `scib`. If a method needs one, its error message names it.

## First steps

Data are a table with samples in rows and features in columns, and a table `obs` with the batch of every sample.

```python
import deepbatch as db

study = db.simulate({"batches": 3, "confounding": 0.4}, seed=1).observed   # or your own tables
x, obs = study.matrix, study.obs

print(db.detect(x, obs, protected="group"))                    # is there a batch effect?
result = db.correct(x, obs, protected="group")                 # remove it, keep the group differences
print(result.method, *result.warnings)
print(db.test_groups(x, obs, "group", contrast=("case", "control")).head())   # which features differ?
db.report(x, obs, "report.html", protected="group")            # all of it in one file
```

`protected` names the biology to keep. If batch and biology cannot be separated, `correct` stops and says so.

From raw files, choose the preset for your field first:

```python
study = db.read_maxquant("proteinGroups.txt").with_obs(samples)
ready = db.prepare(study.matrix, study.obs, "proteomics")      # filter, log2, fill gaps
db.report(ready.matrix, ready.obs, "report.html", protected="group", steps=ready.steps)
```

Or stay in the terminal:

```sh
deepbatch report table.csv samples.csv --type proteomics --protect group -o report.html
```

## Guides

- [Which method should I use?](https://github.com/YaoxiangLi/deepbatch-python/blob/main/docs/choosing.md)
- [All methods](https://github.com/YaoxiangLi/deepbatch-python/blob/main/docs/methods/README.md), one page each, with when to use them, when not to, and the paper
- [Benchmarks, and why `shrink` is the default](https://github.com/YaoxiangLi/deepbatch-python/blob/main/docs/benchmark.md), and what our benchmark cannot tell
- Tutorials on public data: [RNA-seq](https://github.com/YaoxiangLi/deepbatch-python/blob/main/docs/tutorials/rnaseq.md), [ATAC-seq](https://github.com/YaoxiangLi/deepbatch-python/blob/main/docs/tutorials/atac.md),
  [metabolomics](https://github.com/YaoxiangLi/deepbatch-python/blob/main/docs/tutorials/metabolomics.md), [single-cell RNA](https://github.com/YaoxiangLi/deepbatch-python/blob/main/docs/tutorials/scrna.md) and
  [single-cell ATAC](https://github.com/YaoxiangLi/deepbatch-python/blob/main/docs/tutorials/scatac.md)
- [Estimates and benchmarks in detail](https://github.com/YaoxiangLi/deepbatch-python/blob/main/docs/diagnostics.md)

## Good to know

`correct` picks `shrink` unless the design asks for another. It applies the idea of [ashr](https://doi.org/10.1093/biostatistics/kxw041)
(Stephens 2017) to batch shifts: it removes no more than the data support, so data without a batch effect stay nearly as they are. In our benchmark it did as well as ComBat on real data, and better on
simulated data. `correct(x, obs, method="combat")` gives the classic.

Corrected values suit plots, clustering and prediction. To find features that differ between groups, use `test_groups` on the
original data: tests on corrected values look more certain than they are.

Licence: Artistic-2.0. Some optional packages behind single methods have other licences, named on the method's page.
