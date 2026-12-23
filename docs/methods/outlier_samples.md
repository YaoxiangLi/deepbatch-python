# Unusual samples within a batch

Suits a first check for failed samples, which can distort any correction. Needs five samples per batch, finds only clear outliers, and can mistake strong unnamed biology for a fault.

- **Id:** `outlier_samples`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.outlier_samples(x, obs)
```

```r
library(deepbatch)
outlierSamples(x, samples)
```

## Reference

Part of deepbatch itself.

[All methods](README.md)
