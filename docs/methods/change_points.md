# Run-order change points

Suits long runs with unknown or doubtful batch borders, because it uses the run order and not the batch labels. Needs a run order without repeats, and gradual drift can also show up as jumps.

- **Id:** `change_points`
- **Data:** any
- **Needs:** the run order
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="change_points")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "change_points")
```

## Reference

Part of deepbatch itself.

[All methods](README.md)
