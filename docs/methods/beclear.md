# BEclear

Suits methylation beta values when only some genes in some batches are affected, because it leaves all other values alone. Cannot protect covariates, so a batch that holds more of one group can lose real differences, and can miss effects in batches of fewer than five samples.

- **Id:** `beclear`
- **Data:** methylation
- **Needs:** batch labels
- **Python:** –
- **R:** BEclear
- **Licence of the package behind it:** GPL-3

```r
library(deepbatch)
correctBatch(x, samples, "beclear")
```

## Reference

Akulenko R, Merl M, Helms V (2016). BEclear: Batch Effect Detection and Adjustment in DNA Methylation Data. PLOS ONE 11(8), e0159921. https://doi.org/10.1371/journal.pone.0159921

[All methods](README.md)
