# No correction

Suits data without a clear batch effect, and serves as the baseline for every comparison. Leaves any batch effect in the data.

- **Id:** `none`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.correct(x, obs, method="none")
```

```r
library(deepbatch)
correctBatch(x, samples, "none")
```

## Reference

Standard practice, without a paper to cite.

[All methods](README.md)
