# Per-feature Brown-Forsythe variance tests

Suits finding features whose spread differs between batches. Raises false alarms with fewer than ten samples in a batch, and ignores the protected covariates.

- **Id:** `feature_scale`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="feature_scale")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "feature_scale")
```

## Reference

Brown MB, Forsythe AB (1974). Robust Tests for the Equality of Variances. Journal of the American Statistical Association 69(346), 364-367. https://doi.org/10.1080/01621459.1974.10482955

[All methods](README.md)
