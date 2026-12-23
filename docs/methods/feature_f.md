# Per-feature partial F tests

Suits finding which features shift between batches once the protected covariates are accounted for. Assumes independent samples and roughly normal values with the same spread in every batch.

- **Id:** `feature_f`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="feature_f")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "feature_f")
```

## Reference

Standard practice, without a paper to cite.

[All methods](README.md)
