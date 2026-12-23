# Longitudinal ComBat

Suits studies that measured the same subjects several times, because it does not take the similarity of repeats for noise. Needs subjects with more than one sample, and assumes that each subject differs from the others by a constant level.

- **Id:** `longcombat`
- **Data:** any
- **Needs:** batch labels, subject labels
- **Python:** native
- **R:** native
- **Python settings and defaults:** subject='subject'
- **Licence of the package behind it:** MIT / Artistic-2.0

For repeated samples of the same subjects. Protect the time of sampling too, or batch may take part of its effect.

```python
import deepbatch as db
db.correct(x, obs, method="longcombat")
```

```r
library(deepbatch)
correctBatch(x, samples, "longcombat")
```

## Reference

Beer JC, Tustison NJ, Cook PA, et al. (2020). Longitudinal ComBat: A method for harmonizing longitudinal multi-scanner imaging data. NeuroImage 220, 117129. https://doi.org/10.1016/j.neuroimage.2020.117129

[All methods](README.md)
