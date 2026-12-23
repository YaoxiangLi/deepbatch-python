# Harmony

Suits single cells as a fast first choice when batches share cell types. Corrects an embedding and not expression values, and can leave batches apart when they share no cell types.

- **Id:** `harmony`
- **Data:** scrna, scatac, cytometry
- **Needs:** batch labels
- **Python:** harmonypy
- **R:** harmony
- **Python settings and defaults:** theta=None
- **Licence of the package behind it:** GPL-3

Corrects an embedding, not the matrix. Can leave data unchanged when every cluster holds a single batch.

```python
import deepbatch as db
db.integrate(embedding, obs, method="harmony")
```

```r
library(deepbatch)
integrateCells(cells, method = "harmony")
```

## Reference

Korsunsky I, Millard N, Fan J, et al. (2019). Fast, sensitive and accurate integration of single-cell data with Harmony. Nature Methods 16(12), 1289-1296. https://doi.org/10.1038/s41592-019-0619-0

[All methods](README.md)
