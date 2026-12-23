# QC RSD and D-ratio

Suits metabolomics and proteomics runs with repeated QC samples, to judge how precise each feature is. Needs intensities and not log values, and looks too good when the same QC samples were used for the correction.

- **Id:** `qc_metrics`
- **Data:** metabolomics, proteomics
- **Needs:** repeated QC samples
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.qc_metrics(qc_samples, study_samples)
```

```r
library(deepbatch)
qcMetrics(x, samples)
```

## Reference

Broadhurst D, Goodacre R, Reinke SN, et al. (2018). Guidelines and considerations for the use of system suitability and quality control samples in mass spectrometry assays applied in untargeted clinical metabolomic studies. Metabolomics 14(6), 72. https://doi.org/10.1007/s11306-018-1367-3

[All methods](README.md)
