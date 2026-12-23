# reComBat (regularised)

Suits large collections of public data whose many batches and covariates make ordinary ComBat impossible to fit. Assumes that all sources of variation are recorded, and cannot truly separate batch from biology when the two overlap completely.

- **Id:** `recombat`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native
- **Python settings and defaults:** penalty=1e-09, reference_batch=None, mean_only=False, parametric=True
- **Licence of the package behind it:** BSD-3-Clause

Ridge penalty for many or overlapping covariates. Runs when batch and covariates are confounded, but the split between them then rests on the penalty. Centres the features first, unlike the original code.

```python
import deepbatch as db
db.correct(x, obs, method="recombat")
```

```r
library(deepbatch)
correctBatch(x, samples, "recombat")
```

## Reference

Adamer MF, Brüningk SC, Tejada-Arranz A, Estermann F, Basler M, Borgwardt K (2022). reComBat: batch-effect removal in large-scale multi-source gene-expression data integration. Bioinformatics Advances 2(1), vbac071. https://doi.org/10.1093/bioadv/vbac071

[All methods](README.md)
