# Missing values by batch

Suits proteomics and metabolomics tables before imputation, to see whether batches miss different features. Needs the values before imputation, and continuous covariates have to be grouped first.

- **Id:** `missing_by_batch`
- **Data:** proteomics, metabolomics
- **Needs:** batch labels
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.missing_by_batch(raw, obs)
```

```r
library(deepbatch)
missingByBatch(raw, samples)
```

## Reference

Landis JR, Heyman ER, Koch GG (1978). Average Partial Association in Three-Way Contingency Tables: A Review and Discussion of Alternative Tests. International Statistical Review / Revue Internationale de Statistique 46(3), 237. https://doi.org/10.2307/1402373

[All methods](README.md)
