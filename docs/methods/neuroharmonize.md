# neuroHarmonize (nonlinear covariates)

Suits imaging measures from several scanners when a covariate such as age has a curved effect. Needs a protected numeric covariate with more than ten values.

- **Id:** `neuroharmonize`
- **Data:** imaging
- **Needs:** batch labels, the biology to keep
- **Python:** neuroHarmonize
- **R:** –
- **Python settings and defaults:** seed=0
- **Licence of the package behind it:** MIT

Smooth effects of numeric covariates such as age; without them it equals combat.

```python
import deepbatch as db
db.correct(x, obs, method="neuroharmonize")
```

## Reference

Pomponio R, Erus G, Habes M, et al. (2020). Harmonization of large MRI datasets for the analysis of brain imaging patterns throughout the lifespan. NeuroImage 208, 116450. https://doi.org/10.1016/j.neuroimage.2019.116450

[All methods](README.md)
