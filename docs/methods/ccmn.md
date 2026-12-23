# CCMN

Suits runs in which the measured metabolites interfere with the internal standards and the groups are known. Leaves unwanted variation that differs between the protected groups, so it cannot repair groups that were measured in separate batches.

- **Id:** `ccmn`
- **Data:** metabolomics
- **Needs:** internal standards, the biology to keep
- **Python:** native
- **R:** native
- **Python settings and defaults:** standards=None, components=1

Expects log2 values. Does not use batch labels.

```python
import deepbatch as db
db.correct(x, obs, method="ccmn", standards=standards)
```

```r
library(deepbatch)
correctBatch(x, samples, "ccmn", standards = standards)
```

## Reference

Redestig H, Fukushima A, Stenlund H, et al. (2009). Compensation for Systematic Cross-Contribution Improves Normalization of Mass Spectrometry Based Metabolomics Data. Analytical Chemistry 81(19), 7974-7980. https://doi.org/10.1021/ac901143w

[All methods](README.md)
