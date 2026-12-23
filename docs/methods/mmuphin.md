# MMUPHin

Suits microbiome counts from several studies or batches, because it allows for many zeros. Assumes that abundances above zero are roughly normal on a log scale, and needs a design in which batch and biology can be separated.

- **Id:** `mmuphin`
- **Data:** microbiome
- **Needs:** batch labels
- **Python:** –
- **R:** MMUPHin
- **Licence of the package behind it:** MIT

```r
library(deepbatch)
correctBatch(x, samples, "mmuphin")
```

## Reference

Ma S, Shungin D, Mallick H, et al. (2022). Population structure discovery in meta-analyzed microbial communities and inflammatory bowel disease using MMUPHin. Genome Biology 23(1), 208. https://doi.org/10.1186/s13059-022-02753-4

[All methods](README.md)
