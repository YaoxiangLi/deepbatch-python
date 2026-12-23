# NOMIS

Suits metabolomics or lipidomics with several internal standards of different classes. Removes biology that leaks into the standards or that varies with them by chance in small studies.

- **Id:** `nomis`
- **Data:** metabolomics
- **Needs:** internal standards
- **Python:** native
- **R:** native
- **Python settings and defaults:** standards=None

Expects log2 values. Does not use batch labels.

```python
import deepbatch as db
db.correct(x, obs, method="nomis", standards=standards)
```

```r
library(deepbatch)
correctBatch(x, samples, "nomis", standards = standards)
```

## Reference

Sysi-Aho M, Katajamaa M, Yetukuri L, Orešič M (2007). Normalization method for metabolomics data using optimal selection of multiple internal standards. BMC Bioinformatics 8(1), 93. https://doi.org/10.1186/1471-2105-8-93

[All methods](README.md)
