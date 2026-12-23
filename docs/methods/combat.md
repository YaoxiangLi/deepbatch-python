# ComBat

Suits most bulk data with known batches, also small ones, because it uses all features together to align level and spread. Needs two samples in every batch, and in uneven designs tests between groups on the corrected values can look too significant.

- **Id:** `combat`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** sva
- **Python settings and defaults:** reference_batch=None, mean_only=False, parametric=True
- **Licence of the package behind it:** Artistic-2.0

Can adjust to a reference batch, correct shifts only, or use nonparametric priors. With protected covariates this equals neuroCombat; checked to 3e-8.

```python
import deepbatch as db
db.correct(x, obs, method="combat")
```

```r
library(deepbatch)
correctBatch(x, samples, "combat")
```

## Reference

Johnson WE, Li C, Rabinovic A (2007). Adjusting batch effects in microarray expression data using empirical Bayes methods. Biostatistics 8(1), 118-127. https://doi.org/10.1093/biostatistics/kxj037

[All methods](README.md)
