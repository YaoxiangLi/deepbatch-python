# RUV-III

Suits studies in which the same samples were measured again in other batches, also when batch and biology overlap. Depends on replicates that link the batches and on the chosen number of factors, and weakens biology that the control features share.

- **Id:** `ruv3`
- **Data:** any
- **Needs:** repeats of the same sample
- **Python:** native
- **R:** native
- **Python settings and defaults:** replicates=None, controls=None, k=2

Uses all features as controls if none are named. Shared reference samples serve as replicates if no column is named.

```python
import deepbatch as db
db.correct(x, obs, method="ruv3")
```

```r
library(deepbatch)
correctBatch(x, samples, "ruv3")
```

## Reference

Molania R, Gagnon-Bartsch JA, Dobrovic A, Speed TP (2019). A new normalization for Nanostring nCounter gene expression data. Nucleic Acids Research 47(12), 6073-6083. https://doi.org/10.1093/nar/gkz433

[All methods](README.md)
