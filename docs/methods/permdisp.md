# PERMDISP

Suits the question whether batches differ in spread, using the original vegan code. Takes no protected covariates, so a different mix of groups can look like unequal spread.

- **Id:** `permdisp`
- **Data:** any
- **Python:** R vegan
- **R:** vegan
- **Licence of the package behind it:** GPL-2

```python
import deepbatch as db
db.r_evaluation(x, obs.batch, method="permdisp")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "permdisp")
```

## Reference

Anderson MJ (2006). Distance-Based Tests for Homogeneity of Multivariate Dispersions. Biometrics 62(1), 245-253. https://doi.org/10.1111/j.1541-0420.2005.00440.x

[All methods](README.md)
