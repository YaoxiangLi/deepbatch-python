# Percentile normalisation

Suits case-control microbiome studies with many controls in every batch, above all to pool several published studies. Returns percentiles and not abundances, and needs about 30 controls in every batch.

- **Id:** `percentile`
- **Data:** microbiome
- **Needs:** batch labels, group labels
- **Python:** native
- **R:** native
- **Python settings and defaults:** group=None, control='control', spread_zeros=True, seed=0

For case-control studies: every value becomes its percentile among the controls of its batch. Written from the publication and checked against the authors' script and PLSDAbatch.

```python
import deepbatch as db
db.correct(x, obs, method="percentile")
```

```r
library(deepbatch)
correctBatch(x, samples, "percentile")
```

## Reference

Gibbons SM, Duvallet C, Alm EJ (2018). Correcting for batch effects in case-control microbiome studies. PLOS Computational Biology 14(4), e1006102. https://doi.org/10.1371/journal.pcbi.1006102

[All methods](README.md)
