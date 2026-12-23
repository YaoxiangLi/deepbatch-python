# Ratio to shared reference

Suits studies with the same reference material in every batch, above all when batch and biology overlap completely. Assumes that the reference reacts to batch like the study samples, and adds noise when a batch holds only one or two reference samples.

- **Id:** `ratio`
- **Data:** any
- **Needs:** batch labels, a shared reference or QC sample in every batch
- **Python:** native
- **R:** native

```python
import deepbatch as db
db.correct(x, obs, method="ratio")
```

```r
library(deepbatch)
correctBatch(x, samples, "ratio")
```

## Reference

Yu Y, Zhang N, Mai Y, et al. (2023). Correcting batch effects in large-scale multiomics studies using a reference-material-based ratio method. Genome Biology 24(1), 201. https://doi.org/10.1186/s13059-023-03047-z

[All methods](README.md)
