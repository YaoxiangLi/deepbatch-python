# TIGER

Suits metabolomics runs with at least five QC samples in every batch. Learns only from the QC samples, so it assumes that QC and study samples drift alike.

- **Id:** `tiger`
- **Data:** metabolomics
- **Needs:** batch labels, a shared reference or QC sample in every batch, the run order
- **Python:** –
- **R:** TIGERr
- **Licence of the package behind it:** GPL (>= 3)

```r
library(deepbatch)
correctBatch(x, samples, "tiger")
```

## Reference

Han S, Huang J, Foppiano F, et al. (2022). TIGER: technical variation elimination for metabolomics data using ensemble learning architecture. Briefings in Bioinformatics 23(2), bbab535. https://doi.org/10.1093/bib/bbab535

[All methods](README.md)
