# Local inverse Simpson index

Suits larger sets such as single cells, to see how many batches meet around each cell. Gives no p-value, and low values are also expected when batches hold different cell types or groups.

- **Id:** `lisi`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="lisi")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "lisi")
```

## Reference

Korsunsky I, Millard N, Fan J, et al. (2019). Fast, sensitive and accurate integration of single-cell data with Harmony. Nature Methods 16(12), 1289-1296. https://doi.org/10.1038/s41592-019-0619-0

[All methods](README.md)
