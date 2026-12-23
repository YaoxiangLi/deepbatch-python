# PVCA

Suits dividing the main variation between batch and other categorical factors. Needs categorical factors, and is uncertain when a factor has only two or three levels.

- **Id:** `pvca`
- **Data:** any
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="pvca")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "pvca")
```

## Reference

Li J, Bushel PR, Chu TM, Wolfinger RD (2009). Principal Variance Components Analysis: Estimating Batch Effects in Microarray Gene Expression Data. In: Batch Effects and Noise in Microarray Experiments, 141-154. Wiley. https://doi.org/10.1002/9780470685983.ch12

[All methods](README.md)
