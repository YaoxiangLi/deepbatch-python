# RNA-seq: four reference samples, many laboratories

The Quartet project sent the same four RNA samples (D5, D6, F7 and M8) to several laboratories. The true differences
between the samples are the same everywhere, so any difference between laboratories is a batch effect. The data are
log2 expression values of 2,000 genes and are downloaded once, from the authors' repository.

```python
import deepbatch as db
from deepbatch import plots

quartet = db.load_dataset("quartet-rna")
x, obs = quartet.matrix, quartet.obs[["batch", "group", "reference"]]
print(x.shape)
print(obs.groupby(["batch", "group"]).size().unstack())
```

```
(120, 2000)
group        D5  D6  F7  M8
batch                      
P_BGI_L3_B1   3   3   3   3
P_ILM_L1_B1   3   3   3   3
P_ILM_L6_B1   3   3   3   3
P_ILM_L8_B1   3   3   3   3
R_BGI_L3_B1   3   3   3   3
R_BGI_L6_B1   3   3   3   3
R_BGI_L7_B1   3   3   3   3
R_ILM_L2_B1   3   3   3   3
R_ILM_L2_B2   3   3   3   3
R_ILM_L8_B1   3   3   3   3
```

## Is there a batch effect?

Every batch holds every sample, so the design is balanced. Name the group as protected: the tests then ask what batch
explains on top of it.

```python
found = db.detect(x, obs, protected="group")
found.table[["method", "metric", "value"]].round(3).to_string(index=False)
```

```
       method                         metric  value
     adaptive                       dense_r2  0.701
     adaptive                      sparse_r2  0.991
     adaptive                   permanova_r2  0.781
     adaptive                    permanova_F 42.391
     adaptive                        dense_p  0.001
     adaptive                       sparse_p  0.001
     adaptive                      omnibus_p  0.001
     adaptive                    permanova_p  0.001
     variance              batch_share_total  0.712
     variance          batch_share_remaining  0.781
     variance adjusted_batch_share_remaining  0.763
          pcr              batch_share_total  0.790
          pcr          batch_share_remaining  0.876
          pcr adjusted_batch_share_remaining  0.865
          pcr              retained_fraction  0.901
          pcr                     components 37.000
   dispersion                              F 48.893
   dispersion                        p_value  0.001
   dispersion           max_min_spread_ratio  2.078
   silhouette                mean_silhouette  0.193
    feature_f             features_below_q05  0.980
feature_scale             features_below_q05  0.264
```

The omnibus p-value is as small as 999 permutations allow. The next figure shows how much of the variation batch and
group explain, each taken alone.

```python
result = db.correct(x, obs, protected="group")
print(result.method, "-", result.reason)
print(*result.warnings)
plots.plot_variance(x, obs, "batch", ["group"], result.matrix)
```

![The omnibus p-value is as small as 999 permutations allow. The next figure shows how much of the variation batch and](../figures/rnaseq1.png)

```
combat - Batch can be separated from the protected covariates, and ComBat had the lowest error of the established methods in the deepbatch benchmark.
ComBat left 33 of 2000 features as they were, because each has the same value in all samples of some batch, and their batch effect stays. Leave out features that are rarely detected, or use 'limma', which corrects them too.
```

Batch still explains a good part of the variation, and the message says why. Four batches were
prepared by enriching messenger RNA and six by removing ribosomal RNA, and some genes are hardly seen with the first
way. Such a gene has one and the same value in a whole batch, and ComBat does not touch it. Leave these genes out: the
data cannot tell what their values would have been.

```python
seen = x.groupby(obs.batch).std().min() > 0
x = x.loc[:, seen]
result = db.correct(x, obs, protected="group")
print((~seen).sum(), "genes left out")
plots.plot_variance(x, obs, "batch", ["group"], result.matrix)
```

![Batch still explains a good part of the variation, and the message says why. Four batches were](../figures/rnaseq2.png)

```
33 genes left out
```

## Before and after

Before correction the samples group by batch. After it, they group by what they are.

```python
plots.plot_pca(x, obs.group, result.matrix, title="group")
```

![Before and after](../figures/rnaseq3.png)

## A correction that uses only the shared sample

D6 was measured in every batch and can serve as a reference. The ratio method needs no knowledge of the groups, so it
also works when each batch holds different groups. `compare_methods` scores the methods on samples that they have not
seen: `batch_left` should be low and `biology_kept` high.

```python
db.compare_methods(x, obs, protected="group").round(3)
```

```
        batch_left  biology_kept note  rank
method                                     
limma        0.139         0.315        1.0
shrink       0.135         0.300        2.0
combat       0.334         0.331        3.0
ratio        0.425         0.315        4.0
none         0.759         0.315        5.0
```

Here limma and shrink leave less of the batch effect in new samples than ComBat, the default. The default was chosen
for its average over many datasets, and it is not the best on each of them. It is worth running this comparison on your
own data, and `correct(x, obs, method="limma")` is a good choice for this one.

## Your own data

Start from raw counts with a reader such as `read_salmon`, `read_star` or `read_featurecounts`, then:

```python
study = db.read_featurecounts("counts.txt").with_obs(samples)
ready = db.prepare(study.matrix, study.obs, "rnaseq")                  # filter, log2 counts per million
db.report(ready.matrix, ready.obs, "report.html", protected="group", steps=ready.steps)
```

For differential expression, keep the raw counts and put batch in the model of DESeq2 or edgeR. If a tool needs
corrected counts, use `correct_counts`.
