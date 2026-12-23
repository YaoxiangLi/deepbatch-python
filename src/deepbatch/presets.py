"""Per-field preparation: raw measurements to an analysis-scale matrix, with a written record."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from .model import _matrix

PRESETS = {
    "rnaseq": "Bulk RNA-seq counts",
    "atac": "Bulk ATAC-seq or ChIP-seq peak counts",
    "scrna": "Single-cell RNA-seq counts",
    "scatac": "Single-cell ATAC-seq peak counts",
    "proteomics": "Protein or peptide intensities",
    "metabolomics": "Metabolite or lipid intensities",
    "methylation": "Methylation beta values",
    "microarray": "Microarray intensities, raw or already log2",
    "microbiome": "Taxon counts",
    "cytometry": "Mass or flow cytometry intensities, one row per cell",
    "generic": "Any numeric table already on an analysis scale",
}


@dataclass
class Prepared:
    """Analysis-scale matrix, optional embedding, imputed-value mask and the steps taken."""
    matrix: pd.DataFrame
    obs: pd.DataFrame
    data_type: str
    steps: list
    missing: pd.DataFrame | None = None
    embedding: pd.DataFrame | None = None
    settings: dict = field(default_factory=dict)

    def restore_missing(self, matrix):
        """Put NaN back where values were imputed, for example after correction."""
        return matrix if self.missing is None else matrix.mask(self.missing)


def _need_counts(x):
    if (x < 0).any() or (x != np.floor(x)).any():
        raise ValueError("This preset needs raw, nonnegative integer counts.")


def _filter(x, keep, steps, text):
    if not keep.any():
        raise ValueError("No feature passes the filter. Check the data type and the scale of the values.")
    steps.append(f"{text}: kept {int(keep.sum())} of {len(keep)} features.")
    return x.loc[:, keep]


def _components(y, k):
    if min(y.shape) > max(1000, 10 * k):  # The first components alone, which is much faster for many cells.
        u, s, _ = svds(y, k, v0=np.random.default_rng(0).normal(size=min(y.shape)))
        u, s = u[:, ::-1], s[::-1]
    else:
        u, s, _ = np.linalg.svd(y, full_matrices=False)
    k = min(k, int((s > s[0] * 1e-10).sum()))
    sign = np.sign(u[np.abs(u[:, :k]).argmax(0), np.arange(k)])
    return u[:, :k] * s[:k] * sign


def _variable(raw, groups, count):
    """Mark features with high dispersion for their mean, judged inside each batch.

    Ranking within batches keeps genes that merely differ between batches out
    of the embedding.
    """
    p = raw.shape[1]
    ranks = np.zeros(p)
    for g in pd.unique(groups):
        part = raw[groups == g]
        if len(part) < 3:
            continue
        mean, var = part.mean(0), part.var(0, ddof=1)
        disp = np.log(np.maximum(np.divide(var, mean, out=np.zeros(p), where=mean > 0), 1e-12))
        bins = np.floor((pd.Series(mean).rank(method="first").to_numpy() - 1) * 20 / p)
        dev = disp - pd.Series(disp).groupby(bins).transform("median").to_numpy()
        mad = pd.Series(np.abs(dev)).groupby(bins).transform("median").to_numpy()
        z = np.divide(dev, mad, out=np.zeros(p), where=mad > 0)
        z[mean == 0] = -np.inf
        ranks += pd.Series(-z.round(10)).rank(method="average").to_numpy()
    return pd.Series(ranks).rank(method="first").to_numpy() <= count


def prepare(matrix, obs, data_type, *, max_missing=0.2, impute="feature_min", normalize=None, min_cpm=1.0,
            variable_features=2000, components=30, cofactor=5,
            batch="batch"):
    """Turn raw measurements into a matrix ready for detect() and correct().

    data_type: a key of PRESETS.
    normalize: intensity data only. 'median' aligns sample medians, 'none' skips it.
      The default is 'median' for proteomics and 'none' for metabolomics.
    impute: intensity data only. 'feature_min' fills with half of the smallest
      observed intensity, 'knn' averages the most similar samples, 'none' keeps
      complete features only. Imputed cells are recorded in `missing`.
    cofactor: cytometry only. Values well below it stay on a linear scale, larger
      ones on a log scale. 5 suits mass cytometry, about 150 flow cytometry and
      about 6,000 spectral flow cytometry.
    batch: name of the batch column, if there is one.
    """
    if data_type not in PRESETS:
        raise ValueError(f"Unknown data type '{data_type}'. Choose from: {', '.join(PRESETS)}.")
    intensity = data_type in ("proteomics", "metabolomics")
    values = _matrix(matrix, allow_missing=intensity)
    if not matrix.index.isin(obs.index).all():
        raise ValueError("Every sample needs a row in obs.")
    x = pd.DataFrame(values, index=matrix.index, columns=matrix.columns)
    obs, steps, missing, embedding = obs.loc[x.index], [], None, None

    if data_type in ("rnaseq", "atac"):
        _need_counts(values)
        size = values.sum(1)
        if (size <= 0).any():
            raise ValueError("Some samples have no counts.")
        cpm = values / size[:, None] * 1e6
        least = max(2, int(np.ceil(0.1 * len(x))))
        x = _filter(x, (cpm >= min_cpm).sum(0) >= least, steps, f"At least {min_cpm:g} CPM in {least} samples")
        prior = 2 * size / size.mean()
        # The prior scales with library size, as in edgeR, so depth alone does not move low counts.
        x = np.log2((x.add(prior, axis=0)).div(size + 2 * prior, axis=0) * 1e6)
        steps.append("Log2 counts per million with a depth-scaled prior count of 2.")
    elif data_type in ("scrna", "scatac"):
        _need_counts(values)
        size = values.sum(1)
        if (size <= 0).any():
            raise ValueError("Some cells have no counts; remove them first.")
        if data_type == "scrna":
            x = _filter(x, (values > 0).sum(0) >= 3, steps, "Detected in at least 3 cells")
            x = np.log1p(x.div(size, axis=0) * 1e4)
            steps.append("Natural log of counts per 10,000, plus one.")
            if x.shape[1] > variable_features:
                groups = obs[batch].to_numpy() if batch in obs else np.zeros(len(x))
                top = _variable(np.expm1(x.to_numpy()), groups, variable_features)
                x = _filter(x, top, steps, "Most variable features" + (" within batches" if batch in obs else ""))
            y = x.to_numpy() - x.to_numpy().mean(0)
            sd = y.std(0, ddof=1)
            y = np.clip(y / np.where(sd > 0, sd, 1), -10, 10)
            score = _components(y - y.mean(0), components)
            prefix = "PC"
        else:
            on = (values > 0).astype(float)
            x = _filter(x, on.sum(0) >= max(3, 0.005 * len(x)), steps, "Open in enough cells")
            on = (x.to_numpy() > 0).astype(float)
            tf = on / on.sum(1, keepdims=True).clip(min=1)
            idf = len(x) / on.sum(0)
            x = pd.DataFrame(np.log1p(tf * idf * 1e4), index=x.index, columns=x.columns)
            steps.append("Binarised, then log TF-IDF with scale factor 10,000.")
            score = _components(x.to_numpy(), components + 1)
            depth = np.abs([np.corrcoef(score[:, j], np.log(size))[0, 1] for j in range(score.shape[1])])
            if depth[0] > 0.5:
                score = score[:, 1:]
                steps.append(f"Dropped the first LSI component (correlation with depth {depth[0]:.2f}).")
            score = score[:, :components]
            prefix = "LSI"
        embedding = pd.DataFrame(score, index=x.index, columns=[f"{prefix}{i + 1}" for i in range(score.shape[1])])
        steps.append(f"{score.shape[1]} components.")
    elif intensity:
        x = np.log2(x.where(x > 0))
        rate = x.isna().mean()
        x = _filter(x, (rate <= (0 if impute == "none" else max_missing)).to_numpy(), steps,
                    f"Missing in at most {0 if impute == 'none' else max_missing:.0%} of samples")
        steps.append("Zeros treated as missing; log2 intensities.")
        how = normalize or ("median" if data_type == "proteomics" else "none")
        if how == "median":
            med = x.median(axis=1)
            x = x.sub(med - med.mean(), axis=0)
            steps.append("Sample medians aligned.")
        elif how != "none":
            raise ValueError("normalize must be 'median' or 'none'.")
        if x.isna().to_numpy().any():
            missing = x.isna()
            if impute == "feature_min":
                x = x.fillna(x.min() - 1)
            elif impute == "knn":
                z = ((x - x.mean()) / x.std().replace(0, 1)).fillna(0).to_numpy()
                d = ((z[:, None, :] - z[None]) ** 2).sum(-1) if len(z) <= 200 else (
                    (z ** 2).sum(1)[:, None] + (z ** 2).sum(1) - 2 * z @ z.T)
                np.fill_diagonal(d, np.inf)
                y = x.to_numpy(copy=True)
                rank = np.argsort(d, axis=1)
                for i, j in np.argwhere(missing.to_numpy()):
                    donors = [r for r in rank[i] if not missing.iat[r, j]][:10]
                    y[i, j] = x.to_numpy()[donors, j].mean()
                x = pd.DataFrame(y, index=x.index, columns=x.columns)
            else:
                raise ValueError("impute must be 'feature_min', 'knn' or 'none'.")
            steps.append(f"Imputed {missing.to_numpy().mean():.1%} of values ({impute}).")
            flag = batch in obs
            if flag:
                by = missing.mean(axis=1).groupby(obs[batch].to_numpy()).mean()
                if by.max() - by.min() > 0.05:
                    steps.append(f"Warning: missingness differs between batches ({by.min():.0%} to {by.max():.0%}), "
                                 "so imputed values can themselves look like a batch effect.")
    elif data_type == "methylation":
        if values.min() < 0 or values.max() > 1:
            raise ValueError("The methylation preset needs beta values between 0 and 1.")
        b = x.clip(1e-3, 1 - 1e-3)
        x = np.log2(b / (1 - b))
        steps.append("Beta values converted to M-values, clipped at 0.001 and 0.999.")
    elif data_type == "microarray":
        if values.max() > 50:
            if values.min() < 0:
                raise ValueError("Raw intensities must not be negative.")
            x = np.log2(x + 1)
            steps.append("Log2 of intensity plus one.")
        else:
            steps.append("Values look like log2 already and were left as they are.")
    elif data_type == "microbiome":
        _need_counts(values)
        if (values.sum(1) <= 0).any():
            raise ValueError("Some samples have no counts.")
        x = _filter(x, (values > 0).mean(0) >= 0.1, steps, "Present in at least 10% of samples")
        y = np.log(x + 0.5)
        x = y.sub(y.mean(axis=1), axis=0)
        steps.append("Centred log-ratio with a pseudocount of 0.5.")
    elif data_type == "cytometry":
        if not 0 < cofactor < np.inf:
            raise ValueError("`cofactor` must be a positive number.")
        largest = values.max()
        if largest < 20:
            raise ValueError(f"The largest value is {largest:.3g}, so the values seem to be transformed already. "
                             "Use the preset 'generic' for them.")
        x = np.arcsinh(x / cofactor)
        steps.append(f"Inverse hyperbolic sine with cofactor {cofactor:g}.")
        if largest > 1e5 and cofactor < 50:
            steps.append("Warning: values this large suggest flow cytometry, where a cofactor of about 150 is usual.")
    else:
        steps.append("Values used as supplied.")
    x = _filter(x, (x.var() > 0).to_numpy(), steps, "Not constant")
    if missing is not None:
        missing = missing[x.columns]
    return Prepared(x, obs, data_type, steps, missing, embedding, dict(max_missing=max_missing, impute=impute))
