# Count-based batch test (edgeR)

Suits raw RNA-seq and ATAC-seq counts, to list the genes or peaks that differ between batches. Needs raw counts with replicates, and takes minutes in Python for a full transcriptome.

- **Id:** `count_batch_tests`
- **Data:** rnaseq, atacseq
- **Needs:** batch labels
- **Python:** inmoose
- **R:** edgeR
- **Licence of the package behind it:** GPL (>=2)

```python
import deepbatch as db
db.count_batch_tests(counts, obs)
```

```r
library(deepbatch)
countBatchTests(counts, samples)
```

## Reference

Lund SP, Nettleton D, McCarthy DJ, Smyth GK (2012). Detecting Differential Expression in RNA-sequence Data Using Quasi-likelihood with Shrunken Dispersion Estimates. Statistical Applications in Genetics and Molecular Biology 11(5). https://doi.org/10.1515/1544-6115.1826

[All methods](README.md)
