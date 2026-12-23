# CytoNorm

Suits cytometry studies with the same control sample in every batch. Assumes that batches differ less than cell types do, and that the control cells cover the whole range of every marker.

- **Id:** `cytonorm`
- **Data:** cytometry
- **Needs:** batch labels, a shared reference or QC sample in every batch
- **Python:** cytonormpy
- **R:** –
- **Python settings and defaults:** clusters=10
- **Licence of the package behind it:** MIT (Python)

```python
import deepbatch as db
db.correct(x, obs, method="cytonorm")
```

## Reference

Van Gassen S, Gaudilliere B, Angst MS, Saeys Y, Aghaeepour N (2020). CytoNorm: A Normalization Algorithm for Cytometry Data. Cytometry Part A 97(3), 268-278. https://doi.org/10.1002/cyto.a.23904

[All methods](README.md)
