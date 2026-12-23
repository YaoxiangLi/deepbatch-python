# RUVSeq (RUVg, RUVs)

Suits RNA-seq counts with control genes, alone or together with replicate samples. Depends on control genes that do not respond to the biology and on the chosen number of factors.

- **Id:** `ruvseq`
- **Data:** rnaseq
- **Needs:** features that should not differ between groups
- **Python:** native
- **R:** RUVSeq
- **Python settings and defaults:** controls=None, replicates=None, k=1
- **Licence of the package behind it:** Artistic-2.0

```python
import deepbatch as db
db.correct_counts(counts, obs, method="ruvseq", controls=controls)
```

```r
library(deepbatch)
correctCounts(counts, samples, "ruvseq", controls = controls)
```

## Reference

Risso D, Ngai J, Speed TP, Dudoit S (2014). Normalization of RNA-seq data using factor analysis of control genes or samples. Nature Biotechnology 32(9), 896-902. https://doi.org/10.1038/nbt.2931

[All methods](README.md)
