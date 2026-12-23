# Intraclass correlation of replicates

Suits studies with repeated measurements of the same samples, to see which features are reproducible. Depends on how different the samples are, so values from different studies cannot be compared.

- **Id:** `icc`
- **Data:** any
- **Needs:** repeats of the same sample
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="icc")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "icc")
```

## Reference

Shrout PE, Fleiss JL (1979). Intraclass correlations: Uses in assessing rater reliability. Psychological Bulletin 86(2), 420-428. https://doi.org/10.1037/0033-2909.86.2.420

[All methods](README.md)
