# QC robust spline

Suits runs with at least five QC samples in every batch and smooth drift. Assumes that QC and study samples drift alike, and can follow noise when QC samples are few.

- **Id:** `qc_spline`
- **Data:** metabolomics
- **Needs:** batch labels, a shared reference or QC sample in every batch, the run order
- **Python:** native
- **R:** pmp
- **Licence of the package behind it:** GPL-3

```python
import deepbatch as db
db.correct(x, obs, method="qc_spline")
```

```r
library(deepbatch)
correctBatch(x, samples, "qc_spline")
```

## Reference

Kirwan JA, Broadhurst DI, Davidson RL, Viant MR (2013). Characterising and correcting batch variation in an automated direct infusion mass spectrometry (DIMS) metabolomics workflow. Analytical and Bioanalytical Chemistry 405(15), 5147-5157. https://doi.org/10.1007/s00216-013-6856-7

[All methods](README.md)
