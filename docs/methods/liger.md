# LIGER

Suits single cells when both shared and batch-specific features matter, including scATAC data. Favours mixing batches over keeping fine differences between cells.

- **Id:** `liger`
- **Data:** scrna, scatac
- **Needs:** batch labels
- **Python:** pyliger
- **R:** rliger
- **Python settings and defaults:** lam=5.0
- **Licence of the package behind it:** GPL-3

For raw counts; returns an embedding. Select align = "centroidAlign" in R when a batch has fewer than 200 cells. rliger and pyliger use the same model but give different numbers. rliger needs the system library GMP to install.

```python
import deepbatch as db
db.integrate(counts, obs, method="liger")
```

```r
library(deepbatch)
integrateCells(cells, method = "liger")
```

## Reference

Welch JD, Kozareva V, Ferreira A, Vanderburg C, Martin C, Macosko EZ (2019). Single-Cell Multi-omic Integration Compares and Contrasts Features of Brain Cell Identity. Cell 177(7), 1873-1887.e17. https://doi.org/10.1016/j.cell.2019.05.006

[All methods](README.md)
