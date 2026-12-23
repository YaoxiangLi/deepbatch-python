# kBET-style neighbourhood rejection rate

Suits larger sets such as single cells, to see how often the mix of batches around a cell departs from the overall mix. Describes and does not test, because neighbourhoods overlap, and it also rises when batches hold different cell types.

- **Id:** `knn_rejection`
- **Data:** any
- **Python:** native
- **R:** native

Descriptive: neighbourhoods overlap. Not identical to the kBET package.

```python
import deepbatch as db
db.detect(x, obs, methods="knn_rejection")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "knn_rejection")
```

## Reference

Büttner M, Miao Z, Wolf FA, Teichmann SA, Theis FJ (2019). A test metric for assessing single-cell RNA-seq batch correction. Nature Methods 16(1), 43-49. https://doi.org/10.1038/s41592-018-0254-1

[All methods](README.md)
