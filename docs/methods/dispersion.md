# Within-batch dispersion test

Suits the question whether some batches are more spread out than others. Does not see shifts in level, and rejects slightly too often when few samples share a batch and a group.

- **Id:** `dispersion`
- **Data:** any
- **Python:** native
- **R:** native

Slightly liberal (about 7% at a nominal 5%) when batch-by-group cells are very small.

```python
import deepbatch as db
db.detect(x, obs, methods="dispersion")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "dispersion")
```

## Reference

Anderson MJ (2006). Distance-Based Tests for Homogeneity of Multivariate Dispersions. Biometrics 62(1), 245-253. https://doi.org/10.1111/j.1541-0420.2005.00440.x

[All methods](README.md)
