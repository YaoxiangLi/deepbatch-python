# QC-RFSC (statTarget)

Suits one long run with QC samples throughout. Does not use the batch labels, so a step between batches is followed only as well as the nearest QC samples show it.

- **Id:** `qc_rfsc`
- **Data:** metabolomics, proteomics
- **Needs:** batch labels, a shared reference or QC sample in every batch, the run order
- **Python:** native
- **R:** native
- **Python settings and defaults:** trees=500, seed=0
- **Licence of the package behind it:** LGPL (>= 3)

Random forest of QC intensity on run position; ignores batch labels. For the LOESS variant (QC-RLSC) use qc_drift.

```python
import deepbatch as db
db.correct(x, obs, method="qc_rfsc")
```

```r
library(deepbatch)
correctBatch(x, samples, "qc_rfsc")
```

## Reference

Luan H, Ji F, Chen Y, Cai Z (2018). statTarget: A streamlined tool for signal drift correction and interpretations of quantitative mass spectrometry-based omics data. Analytica Chimica Acta 1036, 66-72. https://doi.org/10.1016/j.aca.2018.08.002

[All methods](README.md)
