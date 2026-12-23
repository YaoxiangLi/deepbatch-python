# Adjusted variance shares

Suits a quick answer to how much of the variation follows batch once the protected covariates are accounted for. Sees only shifts in level, and features that vary more count for more.

- **Id:** `variance`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="variance")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "variance")
```

## Reference

Standard practice, without a paper to cite.

[All methods](README.md)
