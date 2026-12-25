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
shrink - Batch can be separated from the protected covariates, and shrink had the lowest average error over simulated and real data in the deepbatch benchmark.
```

Before correction, batch explained most of the variation. After it, batch explains almost nothing.

One thing to watch: four batches were prepared by enriching messenger RNA and six by removing ribosomal RNA, and some
genes are hardly seen with the first way. Such a gene has one and the same value in a whole batch. The correction moves
it to the level of the other batches, but the data cannot tell what its values would have been, so leave it out.

```python
seen = x.groupby(obs.batch).std().min() > 0
x = x.loc[:, seen]
result = db.correct(x, obs, protected="group")
print((~seen).sum(), "genes left out")
```

```
33 genes left out
```

## Before and after

Before correction the samples group by batch. After it, they group by what they are.

```python
plots.plot_pca(x, obs.group, result.matrix, title="group")
```

![Before and after](../figures/rnaseq2.png)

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
shrink       0.127         0.300        2.0
combat       0.334         0.331        3.0
ratio        0.425         0.315        4.0
none         0.759         0.315        5.0
```

Here shrink, the default, and limma leave the least of the batch effect in new samples. ComBat keeps a little more of the
biology, but leaves more than twice as much of the batch effect. The order differs between datasets, so it is worth
running this comparison on your own data.

## Which genes differ?

Use the original data for this question, not the corrected values: tests on corrected values look more certain than they
are. `test_groups` keeps batch in the model.

```python
genes = db.test_groups(x, obs, "group", contrast=("D5", "F7"))
print((genes.bh_q < 0.05).sum(), "of", len(genes), "genes differ between D5 and F7")
genes.sort_values("p_value").head(5)[["estimate", "standard_error", "p_value", "bh_q"]].to_string()
```

```
1171 of 1967 genes differ between D5 and F7
                 estimate  standard_error        p_value          bh_q
ENSG00000114251  2.237717        0.029773  4.227761e-101  8.316005e-98
ENSG00000124496  3.563977        0.054113   1.586804e-94  1.560622e-91
ENSG00000157483  1.270013        0.019896   5.667738e-93  3.716147e-90
ENSG00000265972 -1.407047        0.022793   2.570755e-91  1.264169e-88
ENSG00000224137  2.001863        0.034059   6.790218e-89  2.671272e-86
```

## Your own data

Start from raw counts with a reader such as `read_salmon`, `read_star` or `read_featurecounts`, then:

```python
study = db.read_featurecounts("counts.txt").with_obs(samples)
ready = db.prepare(study.matrix, study.obs, "rnaseq")                  # filter, log2 counts per million
db.report(ready.matrix, ready.obs, "report.html", protected="group", steps=ready.steps)
```

For differential expression from raw counts, put batch in the model of DESeq2 or edgeR. If a tool needs corrected counts,
use `correct_counts`.
