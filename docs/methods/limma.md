# Linear-model offsets (removeBatchEffect)

Suits batches that differ by a shift in level, including batches with a single sample. Does not align differences in spread, and needs a design in which batch and biology can be separated.

- **Id:** `limma`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** limma
- **Licence of the package behind it:** GPL (>= 2)

```python
import deepbatch as db
db.correct(x, obs, method="limma")
```

```r
library(deepbatch)
correctBatch(x, samples, "limma")
```

## Reference

Ritchie ME, Phipson B, Wu D, et al. (2015). limma powers differential expression analyses for RNA-sequencing and microarray studies. Nucleic Acids Research 43(7), e47. https://doi.org/10.1093/nar/gkv007

[All methods](README.md)
