# ANOSIM

Suits reports in ecology and microbiome work, where its R value from 0 to 1 is well known. Ignores the protected covariates, and also reacts when batches differ only in spread.

- **Id:** `anosim`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="anosim")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "anosim")
```

## Reference

Clarke KR (1993). Non-parametric multivariate analyses of changes in community structure. Australian Journal of Ecology 18(1), 117-143. https://doi.org/10.1111/j.1442-9993.1993.tb00438.x

[All methods](README.md)
