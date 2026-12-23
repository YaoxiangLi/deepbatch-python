# Per-batch mean and variance alignment

Suits balanced studies in which batches differ in both level and spread. Removes real biology when groups are uneven across batches, and needs two samples in every batch.

- **Id:** `zscore`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

Removes biology when groups are unbalanced across batches.

```python
import deepbatch as db
db.correct(x, obs, method="zscore")
```

```r
library(deepbatch)
correctBatch(x, samples, "zscore")
```

## Reference

Standard practice, without a paper to cite.

[All methods](README.md)
