# WaveICA

Suits metabolomics runs with a known run order, with or without QC samples. Removes patterns linked to batch, so biology that is uneven across batches is lost unless it is protected.

- **Id:** `waveica`
- **Data:** metabolomics
- **Needs:** batch labels, the run order
- **Python:** native
- **R:** native
- **Python settings and defaults:** components=20, cutoff=0.05

Ported from the WaveICA R package (MIT). Needs run order.

```python
import deepbatch as db
db.correct(x, obs, method="waveica")
```

```r
library(deepbatch)
correctBatch(x, samples, "waveica")
```

## Reference

Deng K, Zhang F, Tan Q, et al. (2019). WaveICA: A novel algorithm to remove batch effects for large-scale untargeted metabolomics data based on wavelet analysis. Analytica Chimica Acta 1061, 60-69. https://doi.org/10.1016/j.aca.2019.02.010

[All methods](README.md)
