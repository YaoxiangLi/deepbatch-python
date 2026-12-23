# Signac LSI integration

Suits scATAC data with the same peaks in every batch. Needs raw peak counts and enough matching cells, and returns an embedding only.

- **Id:** `signac`
- **Data:** scatac
- **Needs:** batch labels
- **Python:** –
- **R:** Signac
- **Licence of the package behind it:** MIT

```r
library(deepbatch)
correctBatch(x, samples, "signac")
```

## Reference

Stuart T, Srivastava A, Madad S, Lareau CA, Satija R (2021). Single-cell chromatin state analysis with Signac. Nature Methods 18(11), 1333-1341. https://doi.org/10.1038/s41592-021-01282-5

[All methods](README.md)
