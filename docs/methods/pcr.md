# Principal component regression

Suits data in which the main patterns matter most, because it measures how much of the leading principal components batch explains. Misses batch effects outside the leading components, which here hold 90% of the variation.

- **Id:** `pcr`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="pcr")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "pcr")
```

## Reference

Büttner M, Miao Z, Wolf FA, Teichmann SA, Theis FJ (2019). A test metric for assessing single-cell RNA-seq batch correction. Nature Methods 16(1), 43-49. https://doi.org/10.1038/s41592-018-0254-1

[All methods](README.md)
