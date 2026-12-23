# Shrunken batch shifts and spread

Suits data with a weak or doubtful batch effect, because it leaves such data nearly unchanged. Is experimental, and corrects too little when shifts are hard to tell from noise.

- **Id:** `shrink`
- **Data:** any
- **Needs:** batch labels
- **Python:** native
- **R:** native

Experimental. Leaves data without a batch effect nearly unchanged.

```python
import deepbatch as db
db.correct(x, obs, method="shrink")
```

```r
library(deepbatch)
correctBatch(x, samples, "shrink")
```

## Reference

Part of deepbatch itself.

[All methods](README.md)
