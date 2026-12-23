# B-MIS

Suits metabolomics with internal standards and pooled QC samples, when many features have no standard of their own. Judges each match on the QC samples, so with few of them a standard can fit by chance.

- **Id:** `bmis`
- **Data:** metabolomics
- **Needs:** internal standards, a shared reference or QC sample in every batch
- **Python:** native
- **R:** native
- **Python settings and defaults:** standards=None, min_gain=0.4, min_rsd=0.1

Expects log2 values. Does not use batch labels.

```python
import deepbatch as db
db.correct(x, obs, method="bmis", standards=standards)
```

```r
library(deepbatch)
correctBatch(x, samples, "bmis", standards = standards)
```

## Reference

Boysen AK, Heal KR, Carlson LT, Ingalls AE (2018). Best-Matched Internal Standard Normalization in Liquid Chromatography–Mass Spectrometry Metabolomics Applied to Environmental Samples. Analytical Chemistry 90(2), 1363-1369. https://doi.org/10.1021/acs.analchem.7b04400

[All methods](README.md)
