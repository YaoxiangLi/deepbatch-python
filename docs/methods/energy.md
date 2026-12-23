# Energy-distance test

Suits finding any difference in distribution between batches, not only in the mean. Ignores the protected covariates and does not say which features differ.

- **Id:** `energy`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="energy")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "energy")
```

## Reference

Rizzo ML, Székely GJ (2010). DISCO analysis: A nonparametric extension of analysis of variance. The Annals of Applied Statistics 4(2), 1034-1055. https://doi.org/10.1214/09-AOAS245

[All methods](README.md)
