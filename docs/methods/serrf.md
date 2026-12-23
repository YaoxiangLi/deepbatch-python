# SERRF

Suits large untargeted metabolomics or lipidomics runs with at least eight QC samples in every batch. Learns from related features in the QC samples, so small panels give it too little to learn from.

- **Id:** `serrf`
- **Data:** metabolomics
- **Needs:** batch labels, a shared reference or QC sample in every batch, the run order
- **Python:** native
- **R:** native
- **Python settings and defaults:** neighbors=10, trees=200, seed=0, jobs=1

Written from the publication and the behaviour of the original web tool. Under the original rules it gives a similar precision on the SERRF example data (median RSD 5.1% versus 5.4%). The version here aligns batches on QC samples instead of study samples.

```python
import deepbatch as db
db.correct(x, obs, method="serrf")
```

```r
library(deepbatch)
correctBatch(x, samples, "serrf")
```

## Reference

Fan S, Kind T, Cajka T, et al. (2019). Systematic Error Removal Using Random Forest for Normalizing Large-Scale Untargeted Lipidomics Data. Analytical Chemistry 91(5), 3590-3596. https://doi.org/10.1021/acs.analchem.8b05592

[All methods](README.md)
