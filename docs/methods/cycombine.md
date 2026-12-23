# cyCombine

Suits cytometry data without a shared control sample, also across technologies. Needs conditions that overlap between batches, and cells cleaned of debris and doublets beforehand.

- **Id:** `cycombine`
- **Data:** cytometry
- **Needs:** batch labels
- **Python:** native
- **R:** native
- **Python settings and defaults:** grid=(8, 8), scaling='zscore', clusters=None, seed=None
- **Licence of the package behind it:** MIT

Runs ComBat inside clusters of similar cells. Samples are cells, on the scale of the cytometry preset. Reliable cell types given as `clusters` work better than the self-organising map used otherwise. With the same clusters the values equal those of the cyCombine R package. The 'rank' scaling suits batches from different instruments.

```python
import deepbatch as db
db.correct(x, obs, method="cycombine")
```

```r
library(deepbatch)
correctBatch(x, samples, "cycombine")
```

## Reference

Pedersen CB, Dam SH, Barnkob MB, et al. (2022). cyCombine allows for robust integration of single-cell cytometry datasets within and across technologies. Nature Communications 13(1), 1698. https://doi.org/10.1038/s41467-022-29383-5

[All methods](README.md)
