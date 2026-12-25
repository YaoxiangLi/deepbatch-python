# Shrunken batch shifts and spread

Suits most bulk data, including tiny batches and batch effects in only a few features, and leaves data without a batch effect nearly unchanged. Moves whole batches, so it leaves drift within batches in place and is not made for single cells.

- **Id:** `shrink`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

The default in Python. Applies the idea of ashr (Stephens 2017) to batch shifts, with our own code: judges every feature against its own noise, and learns from all features how many have a batch effect and how large it is. The R package still holds an earlier version, which gives other results.

```python
import deepbatch as db
db.correct(x, obs, method="shrink")
```

```r
library(deepbatch)
correctBatch(x, samples, "shrink")
```

## Reference

Stephens M (2017). False discovery rates: a new deal. Biostatistics 18(2), 275-294. https://doi.org/10.1093/biostatistics/kxw041

[All methods](README.md)
