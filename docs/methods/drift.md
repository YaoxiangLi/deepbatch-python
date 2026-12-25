# Drift along the run order, without QC samples

Suits runs with a known order but without QC samples, to remove slow patterns that many features share and that follow the run beyond chance. Leaves drift in place in small batches, or where the run order follows the groups.

- **Id:** `drift`
- **Data:** any
- **Needs:** batch labels, the run order
- **Python:** native
- **R:** –
- **Python settings and defaults:** waves=3, permutations=200, seed=0

Followed by 'shrink' for the batches themselves.

```python
import deepbatch as db
db.correct(x, obs, method="drift")
```

## Reference

Part of deepbatch itself.

[All methods](README.md)
