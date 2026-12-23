# Surrogate variables for unknown batches

Suits looking for strong patterns that the known batches do not explain, such as unrecorded batches. Can count undeclared biology as a hidden factor.

- **Id:** `sva_factors`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="sva_factors")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "sva_factors")
```

## Reference

Leek JT, Storey JD (2007). Capturing Heterogeneity in Gene Expression Studies by Surrogate Variable Analysis. PLoS Genetics 3(9), e161. https://doi.org/10.1371/journal.pgen.0030161

[All methods](README.md)
