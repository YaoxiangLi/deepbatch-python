# Scanorama

Suits many batches of single cells that share only some of their cell types. Returns an embedding for clustering and maps, not values for testing genes.

- **Id:** `scanorama`
- **Data:** scrna
- **Needs:** batch labels
- **Python:** scanorama
- **R:** –
- **Licence of the package behind it:** MIT

Returns an embedding for clustering and visualisation.

```python
import deepbatch as db
db.integrate(embedding, obs, method="scanorama")
```

## Reference

Hie B, Bryson B, Berger B (2019). Efficient integration of heterogeneous single-cell transcriptomes using Scanorama. Nature Biotechnology 37(6), 685-691. https://doi.org/10.1038/s41587-019-0113-3

[All methods](README.md)
