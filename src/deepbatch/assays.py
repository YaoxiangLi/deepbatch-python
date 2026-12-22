"""Input conversions and diagnostics for molecular assays."""
import numpy as np
import pandas as pd

from .model import _labels, _matrix


def _counts(data):
    x = _matrix(data)
    if (x < 0).any() or (x != np.floor(x)).any():
        raise ValueError("Counts must be nonnegative integers.")
    return x


def log_cpm(counts, *, library_size=None, prior_cpm=0.5):
    """Log2 counts per million on a common feature panel, with a CPM-scale offset.

    Supply total library sizes for a panel subset. Row sums are used by default.
    """
    x = _counts(counts)
    sizes = (x.sum(axis=1) if library_size is None
             else _labels(library_size, counts.index).to_numpy(dtype=float))
    if not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError("Library sizes must be positive and finite.")
    if not np.isfinite(prior_cpm) or prior_cpm <= 0:
        raise ValueError("prior_cpm must be positive and finite.")
    return pd.DataFrame(np.log2(x / sizes[:, None] * 1e6 + prior_cpm),
                        index=counts.index, columns=counts.columns)


def methylation_log_odds(methylated, coverage, *, prior=0.5):
    """Log2 methylated-to-unmethylated count ratio. Uncovered sites remain NaN."""
    m = _counts(methylated)
    n = _counts(coverage)
    if not methylated.index.equals(coverage.index) or not methylated.columns.equals(coverage.columns):
        raise ValueError("Methylated and total counts must have identical axes.")
    if (m > n).any() or not np.isfinite(prior) or prior <= 0:
        raise ValueError("Check methylated counts, coverage and positive finite prior.")
    result = np.log2((m + prior) / (n - m + prior))
    result[n == 0] = np.nan
    return pd.DataFrame(result, index=coverage.index, columns=coverage.columns)


def detection_rates(detected, batch):
    """Per-batch fraction detected for each feature, from an explicit 0/1 mask."""
    x = _matrix(detected)
    if not np.isin(x, [0, 1]).all():
        raise ValueError("Supply a boolean or binary detection mask.")
    labels = _labels(batch, detected.index)
    return pd.DataFrame(x, index=detected.index, columns=detected.columns).groupby(
        labels, observed=True, sort=False).mean()


def _regions(peaks):
    columns = ["chrom", "start", "end"]
    if not isinstance(peaks, pd.DataFrame) or not set(columns).issubset(peaks.columns):
        raise ValueError("Supply BED-style chrom, start, end columns.")
    regions = {}
    for chrom, start, end in peaks[columns].itertuples(index=False, name=None):
        if (not isinstance(chrom, str) or not chrom or
            not isinstance(start, (int, np.integer)) or not isinstance(end, (int, np.integer))
            or start < 0 or end <= start):
            raise ValueError("Use named chromosomes and nonempty half-open integer intervals.")
        regions.setdefault(chrom, []).append((start, end))
    merged = {}
    for chrom, intervals in regions.items():
        spans = []
        for start, end in sorted(intervals):
            if spans and start <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
            else:
                spans.append((start, end))
        merged[chrom] = spans
    return merged


def peak_jaccard(left, right):
    """Base-pair intersection / union for two peak sets on the same genome build.

    Overlapping intervals within a set count once. Two empty sets yield NaN.
    """
    a, b = _regions(left), _regions(right)
    total = sum(end - start for dataset in (a, b) for spans in dataset.values()
                for start, end in spans)
    overlap = 0
    for chrom in a.keys() & b.keys():
        i = j = 0
        while i < len(a[chrom]) and j < len(b[chrom]):
            s, e = a[chrom][i]
            u, v = b[chrom][j]
            overlap += max(0, min(e, v) - max(s, u))
            if e <= v:
                i += 1
            else:
                j += 1
    union = total - overlap
    return overlap / union if union else np.nan

