# batchCorr

Suits untargeted LC-MS data in which groups of features drift in different ways. Needs five QC samples in every batch and enough features to form clusters.

- **Id:** `batchcorr`
- **Data:** metabolomics
- **Needs:** batch labels, a shared reference or QC sample in every batch, the run order
- **Python:** –
- **R:** batchCorr
- **Licence of the package behind it:** GPL-2

```r
library(deepbatch)
correctBatch(x, samples, "batchcorr")
```

## Reference

Brunius C, Shi L, Landberg R (2016). Large-scale untargeted LC-MS metabolomics data correction using between-batch feature alignment and cluster-based within-batch signal intensity drift correction. Metabolomics 12(11), 173. https://doi.org/10.1007/s11306-016-1124-4

[All methods](README.md)
