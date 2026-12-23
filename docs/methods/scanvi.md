# scANVI

Suits large or complex single-cell data in which many cells already have a trusted type. Needs raw counts and training time, and pulls cells towards the types given, so wrong types give a wrong result.

- **Id:** `scanvi`
- **Data:** scrna
- **Needs:** batch labels, cell type labels
- **Python:** scvi-tools
- **R:** –
- **Python settings and defaults:** cell_type=None, unlabeled='unknown', epochs=None, label_epochs=None
- **Licence of the package behind it:** BSD-3-Clause

scVI guided by known cell types; cells without a type are allowed. Trains a neural network on raw counts; returns an embedding, which cannot be used to check the cell types given.

```python
import deepbatch as db
db.integrate(counts, obs, method="scanvi")
```

## Reference

Xu C, Lopez R, Mehlman E, Regier J, Jordan MI, Yosef N (2021). Probabilistic harmonization and annotation of single-cell transcriptomics data with deep generative models. Molecular Systems Biology 17(1), MSB20209620. https://doi.org/10.15252/msb.20209620

[All methods](README.md)
