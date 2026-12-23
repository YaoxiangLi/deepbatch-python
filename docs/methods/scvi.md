# scVI

Suits large single-cell RNA data with complex batch effects. Needs raw counts and many cells, because it trains a neural network.

- **Id:** `scvi`
- **Data:** scrna
- **Needs:** batch labels
- **Python:** scvi-tools
- **R:** –
- **Python settings and defaults:** epochs=None
- **Licence of the package behind it:** BSD-3-Clause

Trains a neural network on raw counts; returns an embedding.

```python
import deepbatch as db
db.integrate(counts, obs, method="scvi")
```

## Reference

Lopez R, Regier J, Cole MB, Jordan MI, Yosef N (2018). Deep generative modeling for single-cell transcriptomics. Nature Methods 15(12), 1053-1058. https://doi.org/10.1038/s41592-018-0229-2

[All methods](README.md)
