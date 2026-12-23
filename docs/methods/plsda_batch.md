# PLSDA-batch

Suits microbiome data on the centred log-ratio scale with a known treatment, including uneven designs. Protects categorical covariates only.

- **Id:** `plsda_batch`
- **Data:** microbiome
- **Needs:** batch labels
- **Python:** –
- **R:** PLSDAbatch
- **Licence of the package behind it:** GPL-3

```r
library(deepbatch)
correctBatch(x, samples, "plsda_batch")
```

## Reference

Wang Y, Lê Cao KA (2023). PLSDA-batch: a multivariate framework to correct for batch effects in microbiome data. Briefings in Bioinformatics 24(2), bbac622. https://doi.org/10.1093/bib/bbac622

[All methods](README.md)
