# Changelog

## 0.4.0 (unreleased)

- `detect`: one call for 12 detection methods, now for any number of batches.
- `correct`: one call for 10 corrections, with automatic choice and a refusal when batch and biology
  cannot be separated.
- `shrink`: experimental correction that leaves data without a batch effect nearly unchanged.
- `compare_methods`: scores corrections on samples not used to estimate them.
- `report`: self-contained HTML report. Plot functions are in `deepbatch.plots`.
- `list_methods`: searchable method list shared with the R package, including planned methods.
- Licence: Artistic-2.0.
