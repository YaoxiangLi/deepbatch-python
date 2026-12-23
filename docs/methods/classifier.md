# Batch-prediction classifier

Suits showing how recognisable batches are, because it predicts the batch of samples it has not seen. Ignores the protected covariates, so uneven groups also make batches predictable.

- **Id:** `classifier`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="classifier")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "classifier")
```

## Reference

Part of deepbatch itself.

[All methods](README.md)
