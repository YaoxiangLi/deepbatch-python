# RUVg on a log scale

Suits data with features that are known not to differ between groups. Removes real biology when the control features respond to it.

- **Id:** `ruvg`
- **Data:** any
- **Needs:** features that should not differ between groups
- **Python:** native
- **R:** native
- **Python settings and defaults:** controls=None, k=2

```python
import deepbatch as db
db.correct(x, obs, method="ruvg", controls=controls)
```

```r
library(deepbatch)
correctBatch(x, samples, "ruvg", controls = controls)
```

## Reference

Risso D, Ngai J, Speed TP, Dudoit S (2014). Normalization of RNA-seq data using factor analysis of control genes or samples. Nature Biotechnology 32(9), 896-902. https://doi.org/10.1038/nbt.2931

[All methods](README.md)
