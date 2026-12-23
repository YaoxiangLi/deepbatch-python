# Per-batch mean centring

Suits balanced studies in which every batch holds the same mix of groups. Removes real biology when groups are uneven across batches.

- **Id:** `center_mean`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

Removes biology when groups are unbalanced across batches.

```python
import deepbatch as db
db.correct(x, obs, method="center_mean")
```

```r
library(deepbatch)
correctBatch(x, samples, "center_mean")
```

## Reference

Standard practice, without a paper to cite.

[All methods](README.md)
