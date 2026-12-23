# Quantile normalisation

Suits samples that should share the same overall distribution of values. Does not use the batch labels, so shifts in single features stay in the data.

- **Id:** `quantile`
- **Data:** microarray, rnaseq, proteomics, methylation
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.correct(x, obs, method="quantile")
```

```r
library(deepbatch)
correctBatch(x, samples, "quantile")
```

## Reference

Bolstad BM, Irizarry RA, Åstrand M, Speed TP (2003). A comparison of normalization methods for high density oligonucleotide array data based on variance and bias. Bioinformatics 19(2), 185-193. https://doi.org/10.1093/bioinformatics/19.2.185

[All methods](README.md)
