# Batch silhouette width

Suits a quick score of how tightly samples of one batch sit together. Gives no p-value and ignores the protected covariates, so uneven groups can look like a batch effect.

- **Id:** `silhouette`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="silhouette")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "silhouette")
```

## Reference

Rousseeuw PJ (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics 20, 53-65. https://doi.org/10.1016/0377-0427(87)90125-7

[All methods](README.md)
