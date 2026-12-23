# Surrogate variable analysis

Suits studies with unrecorded sources of variation and a known biological group. Needs protected covariates, and removes real biology that was not declared.

- **Id:** `sva`
- **Data:** any
- **Needs:** the biology to keep
- **Python:** native
- **R:** sva
- **Python settings and defaults:** permutations=20, rounds=5, seed=0
- **Licence of the package behind it:** Artistic-2.0

Removes estimated hidden factors; does not use the batch labels.

```python
import deepbatch as db
db.correct(x, obs, method="sva")
```

```r
library(deepbatch)
correctBatch(x, samples, "sva")
```

## Reference

Leek JT, Storey JD (2007). Capturing Heterogeneity in Gene Expression Studies by Surrogate Variable Analysis. PLoS Genetics 3(9), e161. https://doi.org/10.1371/journal.pgen.0030161

[All methods](README.md)
