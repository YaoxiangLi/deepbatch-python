# Per-batch median centring

Suits balanced studies with outliers, because the median reacts less to them than the mean. Removes real biology when groups are uneven across batches.

- **Id:** `center_median`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

Removes biology when groups are unbalanced across batches.

```python
import deepbatch as db
db.correct(x, obs, method="center_median")
```

```r
library(deepbatch)
correctBatch(x, samples, "center_median")
```

## Reference

Standard practice, without a paper to cite.

[All methods](README.md)
