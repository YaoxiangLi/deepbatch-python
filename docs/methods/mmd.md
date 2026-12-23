# Maximum mean discrepancy

Suits finding differences of any shape between batches, such as extra clusters. Ignores the protected covariates, and loses power when there are many noisy features.

- **Id:** `mmd`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="mmd")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "mmd")
```

## Reference

Borgwardt KM, Gretton A, Rasch MJ, Kriegel HP, Schölkopf B, Smola AJ (2006). Integrating structured biological data by Kernel Maximum Mean Discrepancy. Bioinformatics 22(14), e49-e57. https://doi.org/10.1093/bioinformatics/btl242

[All methods](README.md)
