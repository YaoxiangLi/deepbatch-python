# EigenMS

Suits mass spectrometry data with unknown systematic trends and a known biological group. Needs protected covariates, and tests between groups on the corrected values look too significant.

- **Id:** `eigenms`
- **Data:** proteomics, metabolomics
- **Needs:** the biology to keep
- **Python:** native
- **R:** native
- **Python settings and defaults:** permutations=100, seed=0
- **Licence of the package behind it:** MIT

Needs protected covariates. Checked against ProteoMM.

```python
import deepbatch as db
db.correct(x, obs, method="eigenms")
```

```r
library(deepbatch)
correctBatch(x, samples, "eigenms")
```

## Reference

Karpievitch YV, Taverner T, Adkins JN, et al. (2009). Normalization of peak intensities in bottom-up MS-based proteomics using singular value decomposition. Bioinformatics 25(19), 2573-2580. https://doi.org/10.1093/bioinformatics/btp426

[All methods](README.md)
