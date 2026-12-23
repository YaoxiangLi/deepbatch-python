# Seurat CCA / RPCA

Suits single cells when batches share cell types but differ strongly, for example between technologies. Favours removing batches over keeping fine differences between cells, and needs enough matching cells in every batch.

- **Id:** `seurat`
- **Data:** scrna, scatac
- **Needs:** batch labels
- **Python:** –
- **R:** Seurat
- **Licence of the package behind it:** MIT

Returns an embedding for clustering and visualisation.

```r
library(deepbatch)
correctBatch(x, samples, "seurat")
```

## Reference

Stuart T, Butler A, Hoffman P, et al. (2019). Comprehensive Integration of Single-Cell Data. Cell 177(7), 1888-1902.e21. https://doi.org/10.1016/j.cell.2019.05.031

[All methods](README.md)
