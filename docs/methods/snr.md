# Reference-material signal-to-noise

Suits studies with repeats of at least two different samples, to see whether real differences stand out from noise. Looks only at the first two principal components, so smaller differences between samples can be missed.

- **Id:** `snr`
- **Data:** any
- **Needs:** repeats of the same sample
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.detect(x, obs, methods="snr")
```

```r
library(deepbatch)
detectBatch(x, samples, methods = "snr")
```

## Reference

Yu Y, Hou W, Liu Y, et al. (2024). Quartet RNA reference materials improve the quality of transcriptomic data through ratio-based profiling. Nature Biotechnology 42(7), 1118-1132. https://doi.org/10.1038/s41587-023-01867-9

[All methods](README.md)
