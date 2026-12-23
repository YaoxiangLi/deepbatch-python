# MNN / fastMNN

Suits single cells when batches hold different mixes of cell types but share at least one. Assumes that the batch effect is smaller than the differences between cell types.

- **Id:** `mnn`
- **Data:** scrna
- **Needs:** batch labels
- **Python:** –
- **R:** batchelor
- **Licence of the package behind it:** GPL-3 (R), BSD-3 (Python)

Returns an embedding for clustering and visualisation.

```r
library(deepbatch)
correctBatch(x, samples, "mnn")
```

## Reference

Haghverdi L, Lun ATL, Morgan MD, Marioni JC (2018). Batch effects in single-cell RNA-sequencing data are corrected by matching mutual nearest neighbors. Nature Biotechnology 36(5), 421-427. https://doi.org/10.1038/nbt.4091

[All methods](README.md)
