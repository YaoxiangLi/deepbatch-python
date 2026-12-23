# scMerge

Suits single-cell RNA data with stably expressed genes and cell types shared between batches. Depends on genes that are truly stable.

- **Id:** `scmerge`
- **Data:** scrna
- **Needs:** batch labels, features that should not differ between groups
- **Python:** –
- **R:** scMerge
- **Licence of the package behind it:** GPL-3

Runs scMerge2() on log-expression. Needs stable genes as controls, at least five per factor. Two cell types that never share a batch can be made alike.

```r
library(deepbatch)
correctBatch(x, samples, "scmerge", controls = controls)
```

## Reference

Lin Y, Ghazanfar S, Wang KYX, et al. (2019). scMerge leverages factor analysis, stable expression, and pseudoreplication to merge multiple single-cell RNA-seq datasets. Proceedings of the National Academy of Sciences 116(20), 9775-9784. https://doi.org/10.1073/pnas.1820006116

[All methods](README.md)
