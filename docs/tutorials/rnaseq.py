# %%
# # RNA-seq: four reference samples, many laboratories
#
# The Quartet project sent the same four RNA samples (D5, D6, F7 and M8) to several laboratories. The true differences
# between the samples are the same everywhere, so any difference between laboratories is a batch effect. The data are
# log2 expression values of 2,000 genes and are downloaded once, from the authors' repository.
import deepbatch as db
from deepbatch import plots

quartet = db.load_dataset("quartet-rna")
x, obs = quartet.matrix, quartet.obs[["batch", "group", "reference"]]
print(x.shape)
print(obs.groupby(["batch", "group"]).size().unstack())
# %%
# ## Is there a batch effect?
#
# Every batch holds every sample, so the design is balanced. Name the group as protected: the tests then ask what batch
# explains on top of it.
found = db.detect(x, obs, protected="group")
found.table[["method", "metric", "value"]].round(3).to_string(index=False)
# %%
# The omnibus p-value is as small as 999 permutations allow. The next figure shows how much of the variation batch and
# group explain, each taken alone.
result = db.correct(x, obs, protected="group")
print(result.method, "-", result.reason)
print(*result.warnings)
plots.plot_variance(x, obs, "batch", ["group"], result.matrix)
# %%
# Before correction, batch explained most of the variation. After it, batch explains almost nothing.
#
# One thing to watch: four batches were prepared by enriching messenger RNA and six by removing ribosomal RNA, and some
# genes are hardly seen with the first way. Such a gene has one and the same value in a whole batch. The correction moves
# it to the level of the other batches, but the data cannot tell what its values would have been, so leave it out.
seen = x.groupby(obs.batch).std().min() > 0
x = x.loc[:, seen]
result = db.correct(x, obs, protected="group")
print((~seen).sum(), "genes left out")
# %%
# ## Before and after
#
# Before correction the samples group by batch. After it, they group by what they are.
plots.plot_pca(x, obs.group, result.matrix, title="group")
# %%
# ## A correction that uses only the shared sample
#
# D6 was measured in every batch and can serve as a reference. The ratio method needs no knowledge of the groups, so it
# also works when each batch holds different groups. `compare_methods` scores the methods on samples that they have not
# seen: `batch_left` should be low and `biology_kept` high.
db.compare_methods(x, obs, protected="group").round(3)
# %%
# Here shrink, the default, and limma leave the least of the batch effect in new samples. ComBat keeps a little more of the
# biology, but leaves more than twice as much of the batch effect. The order differs between datasets, so it is worth
# running this comparison on your own data.
# %%
# ## Which genes differ?
#
# Use the original data for this question, not the corrected values: tests on corrected values look more certain than they
# are. `test_groups` keeps batch in the model.
genes = db.test_groups(x, obs, "group", contrast=("D5", "F7"))
print((genes.bh_q < 0.05).sum(), "of", len(genes), "genes differ between D5 and F7")
genes.sort_values("p_value").head(5)[["estimate", "standard_error", "p_value", "bh_q"]].to_string()
# %%
# ## Your own data
#
# Start from raw counts with a reader such as `read_salmon`, `read_star` or `read_featurecounts`, then:
#
# ```python
# study = db.read_featurecounts("counts.txt").with_obs(samples)
# ready = db.prepare(study.matrix, study.obs, "rnaseq")                  # filter, log2 counts per million
# db.report(ready.matrix, ready.obs, "report.html", protected="group", steps=ready.steps)
# ```
#
# For differential expression from raw counts, put batch in the model of DESeq2 or edgeR. If a tool needs corrected counts,
# use `correct_counts`.
