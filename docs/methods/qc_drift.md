# QC local-linear drift correction

Suits mass spectrometry runs with QC samples at four or more places in every batch, to remove drift within and between batches. Assumes that QC and study samples drift alike, and passes on the noise of the QC samples.

- **Id:** `qc_drift`
- **Data:** metabolomics, proteomics
- **Needs:** batch labels, a shared reference or QC sample in every batch, the run order
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.correct(x, obs, method="qc_drift")
```

```r
library(deepbatch)
correctBatch(x, samples, "qc_drift")
```

## Reference

Dunn WB, Broadhurst D, Begley P, et al. (2011). Procedures for large-scale metabolic profiling of serum and plasma using gas chromatography and liquid chromatography coupled to mass spectrometry. Nature Protocols 6(7), 1060-1083. https://doi.org/10.1038/nprot.2011.335

[All methods](README.md)
