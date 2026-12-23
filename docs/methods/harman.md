# Harman

Suits array data when keeping biology matters more than removing every trace of batch, because it keeps the risk of losing biology below a set limit. Needs a protected group and at least as many features as samples.

- **Id:** `harman`
- **Data:** microarray, methylation
- **Needs:** batch labels, the biology to keep
- **Python:** –
- **R:** Harman
- **Licence of the package behind it:** GPL-3

```r
library(deepbatch)
correctBatch(x, samples, "harman")
```

## Reference

Oytam Y, Sobhanmanesh F, Duesing K, Bowden JC, Osmond-McLeod M, Ross J (2016). Risk-conscious correction of batch effects: maximising information extraction from high-throughput genomic datasets. BMC Bioinformatics 17(1), 332. https://doi.org/10.1186/s12859-016-1212-5

[All methods](README.md)
