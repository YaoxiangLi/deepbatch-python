# scIB metrics

Suits comparing integrated cell embeddings on how well batches mix and cell types stay apart. Needs an embedding and cell-type labels that can be trusted.

- **Id:** `scib`
- **Data:** scrna, scatac
- **Needs:** an embedding of the cells
- **Python:** scib-metrics
- **R:** –
- **Licence of the package behind it:** BSD-3-Clause

```python
import deepbatch as db
db.single_cell_evaluation(adata, ...)
```

## Reference

Luecken MD, Büttner M, Chaichoompu K, et al. (2022). Benchmarking atlas-level data integration in single-cell genomics. Nature Methods 19(1), 41-50. https://doi.org/10.1038/s41592-021-01336-8

[All methods](README.md)
