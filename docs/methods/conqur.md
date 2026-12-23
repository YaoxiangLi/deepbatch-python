# ConQuR

Suits microbiome read counts when the corrected data must again be counts with many zeros. Changes counts clearly even when there is no batch effect, does less well for rare taxa and for many small batches, and cannot work when batch and biology overlap completely.

- **Id:** `conqur`
- **Data:** microbiome
- **Needs:** batch labels
- **Python:** native
- **R:** native
- **Python settings and defaults:** reference_batch=None, quantiles=199
- **Licence of the package behind it:** GPL-3

For raw counts. Written from the publication. With the same random numbers and tie-breaking it gives exactly the counts of the ConQuR package. Here fixed numbers break ties, so every run gives the same result; this changes about 2% of the counts. R needs quantreg only with protected covariates.

```python
import deepbatch as db
db.correct_counts(counts, obs, method="conqur")
```

```r
library(deepbatch)
correctCounts(counts, samples, "conqur")
```

## Reference

Ling W, Lu J, Zhao N, et al. (2022). Batch effects removal for microbiome data via conditional quantile regression. Nature Communications 13(1), 5418. https://doi.org/10.1038/s41467-022-33071-9

[All methods](README.md)
