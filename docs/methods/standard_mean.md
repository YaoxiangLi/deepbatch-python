# Mean of internal standards

Suits targeted runs with a few internal standards that behave like the measured features. Adds the noise of the standards to features that behave differently, such as other compound classes.

- **Id:** `standard_mean`
- **Data:** metabolomics
- **Needs:** internal standards
- **Python:** native
- **R:** native
- **Python settings and defaults:** standards=None

Expects log2 values. Does not use batch labels.

```python
import deepbatch as db
db.correct(x, obs, method="standard_mean", standards=standards)
```

```r
library(deepbatch)
correctBatch(x, samples, "standard_mean", standards = standards)
```

## Reference

Standard practice, without a paper to cite.

[All methods](README.md)
