# proBatch

Suits large proteomics studies whose signal drifts along the run, because it learns the drift from all samples and needs no QC samples. Ignores the protected covariates, so groups must be spread evenly over the run.

- **Id:** `probatch`
- **Data:** proteomics
- **Needs:** batch labels, the run order
- **Python:** –
- **R:** proBatch
- **Licence of the package behind it:** GPL-3

LOESS on all samples of a batch, then median centring; ignores protected covariates.

```r
library(deepbatch)
correctBatch(x, samples, "probatch")
```

## Reference

Čuklina J, Lee CH, Williams EG, et al. (2021). Diagnostics and correction of batch effects in large-scale proteomic studies: a tutorial. Molecular Systems Biology 17(8), e10240. https://doi.org/10.15252/msb.202110240

[All methods](README.md)
