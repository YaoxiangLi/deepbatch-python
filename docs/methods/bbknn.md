# BBKNN

Suits very large sets of single cells when a neighbour graph for clustering or UMAP is enough. Gives no corrected values or embedding, and assumes that batches differ less than cell types do.

- **Id:** `bbknn`
- **Data:** scrna
- **Needs:** batch labels
- **Python:** bbknn
- **R:** –
- **Licence of the package behind it:** MIT

Returns a neighbour graph, not corrected values: batch_balanced_neighbors().

```python
import deepbatch as db
db.batch_balanced_neighbors(embedding, obs)
```

## Reference

Polański K, Young MD, Miao Z, Meyer KB, Teichmann SA, Park JE (2020). BBKNN: fast batch alignment of single cell transcriptomes. Bioinformatics 36(3), 964-965. https://doi.org/10.1093/bioinformatics/btz625

[All methods](README.md)
