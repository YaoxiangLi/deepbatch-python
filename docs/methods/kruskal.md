# Per-feature Kruskal-Wallis tests

Suits tests of single features when values are far from normal or hold outliers, because it uses ranks. Ignores the protected covariates and finds little when batches hold very few samples.

- **Id:** `kruskal`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="kruskal")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "kruskal")
```

## Reference

Kruskal WH, Wallis WA (1952). Use of Ranks in One-Criterion Variance Analysis. Journal of the American Statistical Association 47(260), 583-621. https://doi.org/10.1080/01621459.1952.10483441

[All methods](README.md)
