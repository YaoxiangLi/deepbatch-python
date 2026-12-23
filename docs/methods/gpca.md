# Guided PCA

Suits testing for a batch effect that is not the largest source of variation, which ordinary PCA can miss. Ignores the protected covariates, so uneven groups can look like a batch effect.

- **Id:** `gpca`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="gpca")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "gpca")
```

## Reference

Reese SE, Archer KJ, Therneau TM, et al. (2013). A new statistic for identifying batch effects in high-throughput genomic data that uses guided principal component analysis. Bioinformatics 29(22), 2877-2883. https://doi.org/10.1093/bioinformatics/btt480

[All methods](README.md)
