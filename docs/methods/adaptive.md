# Dense/sparse omnibus permutation test, with Euclidean PERMANOVA

Suits most studies as the first test, because it finds both shifts spread over many features and strong shifts in a few. Assumes independent samples and categorical covariates, and cannot run when no biological group was measured in two batches.

- **Id:** `adaptive`
- **Data:** any
- **Python:** native
- **R:** native

The PERMANOVA part follows Anderson 2001, Austral Ecology, doi 10.1111/j.1442-9993.2001.01070.pp.x.

```python
import deepbatch as db
db.detect(x, obs, methods="adaptive")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "adaptive")
```

## Reference

Part of deepbatch itself.

[All methods](README.md)
