# ComBat-seq

Suits raw RNA-seq counts when the next tool needs whole-number counts. Assumes negative-binomial counts, and needs two samples in every batch and a design in which batch and biology can be separated.

- **Id:** `combat_seq`
- **Data:** rnaseq, scrna
- **Needs:** batch labels
- **Python:** inmoose
- **R:** sva
- **Licence of the package behind it:** Artistic-2.0 (R), GPL-3 (Python)

```python
import deepbatch as db
db.correct_counts(counts, obs, method="combat_seq")
```

```r
library(deepbatch)
correctCounts(counts, samples, "combat_seq")
```

## Reference

Zhang Y, Parmigiani G, Johnson WE (2020). ComBat-seq: batch effect adjustment for RNA-seq count data. NAR Genomics and Bioinformatics 2(3), lqaa078. https://doi.org/10.1093/nargab/lqaa078

[All methods](README.md)
