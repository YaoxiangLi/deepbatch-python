"""Batch detection for any number of batches, with one tidy result table."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import chi2, f as f_dist, kruskal, rankdata

from ._detection_more import anosim_test, mmd_test, pvca
from .design import check_design
from .evaluation import feature_batch_tests, guided_pca, pc_batch_share, silhouette
from .model import _dummies, _labels, _matrix, fit_batch


def bh(p):
    """Benjamini-Hochberg adjustment that leaves NaN in place."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    order = np.flatnonzero(np.isfinite(p))
    order = order[np.argsort(p[order])]
    ranked = p[order] * len(order) / np.arange(1, len(order) + 1)
    out[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return out


def _indicator(codes):
    return (codes[:, None] == np.arange(codes.max() + 1)).astype(float)


def _strata(protected, index):
    if protected is None or protected.shape[1] == 0:
        return np.zeros(len(index), int)
    for name in protected:
        col = protected[name]
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col) and col.nunique() > 10:
            raise ValueError(f"Permutation needs categorical covariates; bin or drop '{name}'.")
    return pd.factorize(pd.Series(list(protected.itertuples(index=False, name=None)), index=index))[0]


def permutation_tests(data, batch, protected=None, *, permutations=999, seed=0):
    """Permutation tests of a batch shift, for two or more batches.

    Labels are exchanged within strata of the protected covariates. 'dense'
    averages the per-feature batch R2, 'sparse' takes its maximum, 'omnibus'
    combines both while paying for the search, and 'permanova' uses the total
    Euclidean sum of squares. Rows must be independent samples.
    """
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(batch, data.index))
    if len(levels) < 2 or permutations < 1:
        raise ValueError("Supply at least two batches and a positive permutation count.")
    groups = _strata(protected, data.index)
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    if not any(np.unique(codes[i]).size > 1 for i in blocks):
        raise ValueError("No stratum contains two batches, so labels cannot be exchanged.")
    n, q = len(x), len(levels) - 1
    if n - len(blocks) - q < 1:
        raise ValueError("Insufficient residual degrees of freedom: too few samples for this many batches and groups.")
    r = x.copy()
    for i in blocks:
        r[i] -= r[i].mean(0)
    ss = (r ** 2).sum(0)
    usable = ss > np.finfo(float).eps * (x ** 2).sum(0) * n
    if not usable.any():
        raise ValueError("No feature varies within strata.")
    r, ss = r[:, usable], ss[usable]

    def score(labels):
        z = (labels[:, None] == np.arange(1, q + 1)).astype(float)
        for i in blocks:
            z[i] -= z[i].mean(0)
        u, s, _ = np.linalg.svd(z, full_matrices=False)
        u = u[:, s > 1e-9 * max(s[0], 1)]
        explained = ((u.T @ r) ** 2).sum(0)
        r2 = explained / ss
        return r2.mean(), r2.max(), explained.sum() / ss.sum()

    rng = np.random.default_rng(seed)
    stats = np.empty((permutations + 1, 3))
    stats[0] = score(codes)
    for k in range(1, permutations + 1):
        labels = codes.copy()
        for i in blocks:
            labels[i] = rng.permutation(codes[i])
        stats[k] = score(labels)
    ranks = rankdata(-np.round(stats, 12), axis=0, method="max")
    p = ranks[0] / len(stats)
    best = ranks[:, :2].min(1)
    df = n - len(blocks) - q
    share = stats[0, 2]
    return pd.Series({"dense_r2": stats[0, 0], "sparse_r2": stats[0, 1], "permanova_r2": share,
                      "permanova_F": share / q / ((1 - share) / df) if share < 1 else np.inf,
                      "dense_p": p[0], "sparse_p": p[1], "omnibus_p": float(np.mean(best <= best[0])),
                      "permanova_p": p[2]})


def dispersion_test(data, batch, protected=None, *, permutations=999, seed=0):
    """Permutation test of unequal spread around batch centroids (Euclidean).

    With protected covariates, spread is measured around batch-by-stratum
    centroids and compared within strata, so that a different mix of biological
    groups in each batch is not mistaken for a technical difference.
    """
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(batch, data.index))
    groups = _strata(protected, data.index)
    if len(levels) < 2 or np.bincount(codes).min() < 2:
        raise ValueError("Every batch needs at least two samples.")
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    blocks = [i for i in blocks if (np.bincount(codes[i]) > 1).sum() > 1]
    if not blocks:
        raise ValueError("No stratum has replicated samples in two batches.")
    rows = np.concatenate(blocks)
    group, lab = groups[rows], codes[rows]
    x = x[rows]
    edges = np.cumsum([0] + [len(i) for i in blocks])
    spans = [np.arange(edges[i], edges[i + 1]) for i in range(len(blocks))]

    def cell_ids(labels):
        return pd.factorize(labels * (group.max() + 1) + group)[0]

    # Work with inner products so that each permutation costs O(n^2), not O(n p).
    z = _indicator(cell_ids(lab))
    size = z.sum(0)
    r = (x - (z / size) @ (z.T @ x)) * np.sqrt(size / np.maximum(size - 1, 1))[z.argmax(1)][:, None]
    raw, null = x @ x.T, r @ r.T

    def stat(gram, labels):
        """F statistic and per-batch mean spread, with centroids refitted for these labels."""
        z = _indicator(cell_ids(labels))
        size = z.sum(0)
        cell = z.argmax(1)
        w = z / size
        inner = gram @ w
        squared = np.diag(gram) - 2 * inner[np.arange(len(gram)), cell] + np.einsum("ij,ij->j", w, inner)[cell]
        use = size[cell] > 1
        d = np.sqrt(np.maximum(squared, 0) * size[cell] / np.maximum(size[cell] - 1, 1))
        v = np.where(use, d, 0.0)
        b = _indicator(labels)[:, 1:] * use[:, None]
        for i in spans:
            j = i[use[i]]
            if len(j):
                v[j] -= v[j].mean()
                b[j] -= b[j].mean(0)
        u, s, _ = np.linalg.svd(b, full_matrices=False)
        u = u[:, s > 1e-9 * max(s[0], 1)]
        between = ((u.T @ v) ** 2).sum()
        within = (v ** 2).sum() - between
        df = use.sum() - len(spans) - u.shape[1]
        if df < 1 or u.shape[1] == 0:
            return np.nan, None
        spread = pd.Series(d[use]).groupby(labels[use]).mean()
        return between / u.shape[1] / (within / df) if within > 0 else np.inf, spread

    lab = pd.factorize(lab)[0]
    rng = np.random.default_rng(seed)
    observed, spread = stat(raw, lab)
    if not np.isfinite(observed):
        raise ValueError("Insufficient replication to compare spread.")
    hits = 0
    for _ in range(permutations):
        labels = lab.copy()
        for i in spans:
            labels[i] = rng.permutation(lab[i])
        value = stat(null, labels)[0]
        hits += not value < observed - 1e-12
    return pd.Series({"F": observed, "p_value": (1 + hits) / (1 + permutations),
                      "max_min_spread_ratio": spread.max() / spread.min() if spread.min() > 0 else np.nan})


def feature_scale_tests(data, batch):
    """Brown-Forsythe test of unequal variance across batches, per feature."""
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(batch, data.index))
    n = np.bincount(codes)
    if len(levels) < 2 or n.min() < 3:
        raise ValueError("Every batch needs at least three samples.")
    z = np.empty_like(x)
    for i in range(len(levels)):
        z[codes == i] = np.abs(x[codes == i] - np.median(x[codes == i], axis=0))
    means = np.stack([z[codes == i].mean(0) for i in range(len(levels))])
    between = (n[:, None] * (means - z.mean(0)) ** 2).sum(0) / (len(n) - 1)
    within = ((z - means[codes]) ** 2).sum(0) / (len(z) - len(n))
    stat = np.divide(between, within, out=np.full_like(between, np.nan), where=within > 0)
    p = f_dist.sf(stat, len(n) - 1, len(z) - len(n))
    return pd.DataFrame({"F": stat, "p_value": p, "bh_q": bh(p)}, index=data.columns)


def feature_rank_tests(data, batch):
    """Kruskal-Wallis test across batches, per feature."""
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(batch, data.index))
    if len(levels) < 2:
        raise ValueError("At least two observed batches are required.")
    stat, p = np.full(x.shape[1], np.nan), np.full(x.shape[1], np.nan)
    keep = np.ptp(x, axis=0) > 0
    if keep.any():
        stat[keep], p[keep] = kruskal(*[x[codes == i][:, keep] for i in range(len(levels))], axis=0)
    return pd.DataFrame({"H": stat, "p_value": p, "bh_q": bh(p)}, index=data.columns)


def pca_scores(data, components=30):
    """Centred, unscaled PCA scores and variance fractions."""
    x = _matrix(data)
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    power = s ** 2
    if power.sum() <= 0:
        raise ValueError("PCA requires variation.")
    k = min(components, int((s > s[0] * 1e-10).sum()))
    # Fix signs so repeated runs and both languages draw the same picture.
    sign = np.sign(u[np.abs(u[:, :k]).argmax(0), np.arange(k)])
    names = [f"PC{i + 1}" for i in range(k)]
    return (pd.DataFrame(u[:, :k] * s[:k] * sign, index=data.index, columns=names),
            pd.Series(power[:k] / power.sum(), index=names))


def lisi(data, labels, *, perplexity=30):
    """Local inverse Simpson index: the effective number of labels near each sample."""
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(labels, data.index))
    k = min(len(x) - 1, int(3 * perplexity))
    target = min(perplexity, k / 3)
    if target < 2:
        raise ValueError("Too few samples for LISI.")
    dist, idx = cKDTree(x).query(x, k=k + 1)
    out = np.empty(len(x))
    for i in range(len(x)):
        keep = idx[i] != i
        d, nb = dist[i][keep][:k], idx[i][keep][:k]
        d = d - d[0]
        lo, hi, beta = 0.0, np.inf, 1.0 / max(d.mean(), 1e-12)
        for _ in range(60):
            w = np.exp(-d * beta)
            w /= w.sum()
            entropy = -(w[w > 0] * np.log(w[w > 0])).sum()
            if abs(entropy - np.log(target)) < 1e-5:
                break
            if entropy > np.log(target):
                lo, beta = beta, beta * 2 if np.isinf(hi) else (beta + hi) / 2
            else:
                hi, beta = beta, (beta + lo) / 2
        out[i] = 1 / (np.bincount(codes[nb], w, minlength=len(levels)) ** 2).sum()
    return pd.Series(out, index=data.index, name="lisi")


def knn_batch_rejection(data, batch, *, neighbors=None, alpha=0.05):
    """Share of neighbourhoods whose batch mix departs from the overall mix.

    A kBET-style chi-squared test at every sample. Neighbourhoods overlap, so
    treat the rate as a descriptive score and not as a p-value.
    """
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(batch, data.index))
    freq = np.bincount(codes) / len(codes)
    k = neighbors or max(10, int(len(x) / len(levels) / 4))
    if len(levels) < 2 or k >= len(x):
        raise ValueError("Too few samples for the neighbourhood size.")
    _, idx = cKDTree(x).query(x, k=k)
    counts = np.stack([(codes[idx] == i).sum(1) for i in range(len(levels))], axis=1)
    stat = ((counts - k * freq) ** 2 / (k * freq)).sum(1)
    return float((chi2.sf(stat, len(levels) - 1) < alpha).mean())


def energy_test(data, batch, *, permutations=199, seed=0):
    """Energy-distance permutation test of any distributional batch difference."""
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(batch, data.index))
    n = np.bincount(codes)
    if len(levels) < 2 or n.min() < 2:
        raise ValueError("Every batch needs at least two samples.")
    d = cdist(x, x)
    total = d.mean() * len(x) / 2

    def stat(labels):
        z = (labels[:, None] == np.arange(len(n))).astype(float)
        within = (np.einsum("ij,ij->j", z, d @ z) / (2 * n)).sum()
        return (total - within) / total

    rng = np.random.default_rng(seed)
    observed = stat(codes)
    hits = sum(stat(rng.permutation(codes)) >= observed - 1e-12 for _ in range(permutations))
    return pd.Series({"energy_r2": observed, "p_value": (1 + hits) / (1 + permutations)})


def batch_classifier(data, batch, *, folds=5, permutations=199, seed=0):
    """How well batch can be predicted for samples a classifier has not seen.

    Ridge regression on centred features, with folds that do not depend on the
    labels. Balanced accuracy averages the share of correct calls over batches,
    so guessing gives one divided by the number of batches.
    """
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(batch, data.index))
    n, k = len(x), len(levels)
    if k < 2 or np.bincount(codes).min() < 2 or n < 2 * folds:
        raise ValueError("The classifier needs two samples per batch and ten samples in total.")
    fold = np.empty(n, int)
    fold[np.argsort((np.arange(1, n + 1) * 0.6180339887) % 1, kind="stable")] = np.arange(n) % folds
    weights = np.zeros((n, n))
    for v in range(folds):
        tr, te = fold != v, fold == v
        centre = x[tr].mean(0)
        a, b = x[tr] - centre, x[te] - centre
        gram = a @ a.T
        ridge = np.trace(gram) / len(gram)
        if ridge <= 0:
            raise ValueError("The classifier needs variation in the training samples.")
        h = np.linalg.solve(gram + ridge * np.eye(len(gram)), a @ b.T).T
        weights[np.ix_(te, tr)] = h - h.mean(1, keepdims=True)

    def accuracy(labels):
        hit = (weights @ _indicator(labels)).argmax(1) == labels
        return (np.bincount(labels, hit) / np.bincount(labels)).mean()

    rng = np.random.default_rng(seed)
    seen = accuracy(codes)
    hits = sum(accuracy(rng.permutation(codes)) >= seen - 1e-12 for _ in range(permutations))
    return pd.Series({"balanced_accuracy": seen, "chance": 1 / k, "p_value": (1 + hits) / (1 + permutations)})


def change_points(data, order, *, components=5, shortest=5, permutations=999, alpha=0.05, seed=0):
    """Places along the run where the main patterns jump, without using batch labels.

    The run is split where two means describe the leading principal components
    best, and each part is split again while a permutation test supports it.
    Gradual drift can also produce splits. `after_run` is the last sample before
    the jump, `r2` the variation in that stretch that the jump explains.
    """
    values = pd.Series(order, index=data.index).astype(float)
    if values.isna().any() or values.duplicated().any():
        raise ValueError("Change points need a run order that is complete and unique across batches.")
    values = values.sort_values()
    z = pca_scores(data.loc[values.index], components)[0].to_numpy()
    if len(z) < 2 * shortest:
        raise ValueError(f"Change points need at least {2 * shortest} samples.")
    rng = np.random.default_rng(seed)

    def split(part):
        n = len(part)
        part = part - part.mean(0)
        left = np.arange(1, n)[:, None]
        gain = (np.cumsum(part, axis=0)[:-1] ** 2 * n / (left * (n - left))).sum(1)[shortest - 1:n - shortest]
        at = int(gain.argmax())
        return at + shortest, gain[at] / max((part ** 2).sum(), 1e-300)

    found, todo = [], [(0, len(z))]
    while todo:
        lo, hi = todo.pop()
        if hi - lo < 2 * shortest:
            continue
        at, r2 = split(z[lo:hi])
        hits = sum(split(rng.permutation(z[lo:hi]))[1] >= r2 - 1e-12 for _ in range(permutations))
        p = (1 + hits) / (1 + permutations)
        if p <= alpha * (hi - lo) / len(z):  # Short stretches get a smaller share of the error rate.
            found.append((lo + at, values.index[lo + at - 1], values.iloc[lo + at - 1], r2, p))
            todo += [(lo, lo + at), (lo + at, hi)]
    table = pd.DataFrame(found, columns=["position", "after_sample", "after_run", "r2", "p_value"])
    return table.sort_values("position", ignore_index=True)


def hidden_factors(data, batch, protected=None, *, permutations=20, seed=0):
    """Number of strong patterns not explained by the protected covariates.

    batch_r2 is the average share of these patterns that the known batches
    explain; a low value points to unrecorded batches or other hidden sources.
    """
    from ._factors import _hidden_count
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(batch, data.index))
    model = np.ones((len(x), 1))
    if protected is not None and protected.shape[1]:
        model = np.column_stack((model, _dummies(protected).to_numpy()))
    resid = x - model @ (np.linalg.pinv(model) @ x)
    k = _hidden_count(resid, model, permutations, np.random.default_rng(seed))
    if k == 0:
        return pd.Series({"factors": 0.0, "share_of_variation": 0.0, "batch_r2": np.nan})
    u, s, _ = np.linalg.svd(resid, full_matrices=False)
    z = _indicator(codes)
    fitted = z @ ((z.T @ u[:, :k]) / z.sum(0)[:, None])
    return pd.Series({"factors": k, "share_of_variation": (s[:k] ** 2).sum() / (s ** 2).sum(),
                      "batch_r2": ((fitted - u[:, :k].mean(0)) ** 2).sum() / ((u[:, :k] - u[:, :k].mean(0)) ** 2).sum()})


def _repeats(sample, index):
    s = pd.Series(sample).reindex(index)
    if not s.duplicated(keep=False)[s.notna()].any() or s.nunique() < 2:
        raise ValueError("Replicate scores need at least two samples, one of them measured more than once.")
    return s.notna().to_numpy(), pd.factorize(s.dropna())[0]


def replicate_icc(data, sample):
    """One-way intraclass correlation of every feature: 1 means repeats agree perfectly."""
    known, codes = _repeats(sample, data.index)
    x = _matrix(data)[known]
    z = _indicator(codes)
    size, n, k = z.sum(0), len(x), z.shape[1]
    means = (z.T @ x) / size[:, None]
    within = ((x - means[codes]) ** 2).sum(0) / (n - k)
    between = (size[:, None] * (means - x.mean(0)) ** 2).sum(0) / (k - 1)
    typical = (n - (size ** 2).sum() / n) / (k - 1)
    total = between + (typical - 1) * within
    return pd.DataFrame({"icc": np.divide(between - within, total, out=np.full(len(total), np.nan), where=total > 0)},
                        index=data.columns)


def signal_to_noise(data, sample):
    """Distances between different samples against distances between repeats, in decibels.

    Follows the Quartet project: squared distances on the first two principal
    components, weighted by the variation that each explains.
    """
    known, codes = _repeats(sample, data.index)
    scores, share = pca_scores(data[known], 2)
    z = scores.to_numpy() * np.sqrt(share.to_numpy())
    i, j = np.triu_indices(len(z), 1)
    d = ((z[i] - z[j]) ** 2).sum(1)
    same = codes[i] == codes[j]
    return float(10 * np.log10(d[~same].mean() / d[same].mean()))


@dataclass
class Detection:
    """Scalar results in `table`, per-feature results in `features`."""
    table: pd.DataFrame
    features: pd.DataFrame
    design: object
    settings: dict = field(default_factory=dict)

    @property
    def detected(self):
        """True when the default omnibus test rejects at the chosen level."""
        row = self.table[(self.table.method == "adaptive") & (self.table.metric == "omnibus_p")]
        return bool(row.value.iloc[0] < self.settings["alpha"]) if len(row) else None

    def __repr__(self):
        return f"<Detection: design={self.design.status}, detected={self.detected}>\n{self.table.to_string(index=False)}"


DETECT_DEFAULT = ("adaptive", "variance", "pcr", "dispersion", "silhouette", "feature_f", "feature_scale")
DETECT_ALL = DETECT_DEFAULT + ("gpca", "kruskal", "energy", "lisi", "knn_rejection", "classifier", "sva_factors",
                              "change_points", "icc", "snr", "anosim", "mmd", "pvca")


def detect(data, obs, *, batch="batch", protected=(), methods=None, permutations=999, seed=0, alpha=0.05,
           order="order", sample="sample"):
    """Run batch-detection methods and collect them in one table.

    data: samples-by-features DataFrame on an analysis scale (for example log2).
    obs: sample metadata holding the batch column and any protected columns.
    methods: names from DETECT_ALL, 'all', or None for the default set.
    order: run-order column, used by 'change_points'.
    sample: column that is equal for repeats of one sample, used by 'icc' and 'snr'.
    """
    if isinstance(protected, str):
        protected = [protected]
    protected = list(protected)
    missing = {batch, *protected} - set(obs)
    if missing:
        raise ValueError(f"Columns not found in obs: {', '.join(sorted(missing))}.")
    methods = DETECT_DEFAULT if methods is None else DETECT_ALL if methods == "all" else tuple(
        [methods] if isinstance(methods, str) else methods)
    unknown = set(methods) - set(DETECT_ALL)
    if unknown:
        raise ValueError(f"Unknown detection methods: {', '.join(sorted(unknown))}.")
    _matrix(data)
    b = _labels(obs[batch], data.index)
    cov = obs.loc[data.index, protected] if protected else None
    design = check_design(b, cov)
    rows, features = [], {}

    def pcs():
        return pca_scores(data, 30)[0]

    def need(column, name):
        if column not in obs:
            raise ValueError(f"'{name}' needs the column '{column}' in obs.")
        return obs.loc[data.index, column]

    def run(name):
        if name == "adaptive":
            return permutation_tests(data, b, cov, permutations=permutations, seed=seed)
        if name == "variance":
            return fit_batch(data, b, cov).global_scores
        if name == "pcr":
            return pc_batch_share(data, b, cov)
        if name == "dispersion":
            return dispersion_test(data, b, cov, permutations=permutations, seed=seed)
        if name == "silhouette":
            return {"mean_silhouette": silhouette(pcs(), b).mean()}
        if name == "gpca":
            return guided_pca(data, b, permutations=permutations, seed=seed)
        if name == "energy":
            return energy_test(data, b, permutations=permutations, seed=seed)
        if name == "lisi":
            return {"median_lisi": lisi(pcs(), b).median(), "best_possible": 1 / ((b.value_counts(normalize=True) ** 2).sum())}
        if name == "knn_rejection":
            return {"rejection_rate": knn_batch_rejection(pcs(), b)}
        if name == "classifier":
            return batch_classifier(data, b, permutations=permutations, seed=seed)
        if name == "sva_factors":
            return hidden_factors(data, b, cov, seed=seed)
        if name == "change_points":
            jumps = change_points(data, need(order, name), permutations=permutations, alpha=alpha, seed=seed)
            return {"jumps": len(jumps), "largest_r2": jumps.r2.max() if len(jumps) else 0.0}
        if name == "anosim":
            return anosim_test(data, b, permutations=permutations, seed=seed)
        if name == "mmd":
            return mmd_test(data, b, permutations=permutations, seed=seed)
        if name == "pvca":
            return pvca(data, obs, batch=batch, protected=protected)
        if name == "snr":
            return {"decibels": signal_to_noise(data, need(sample, name))}
        if name == "icc":
            features[name] = replicate_icc(data, need(sample, name))
            return {"median_icc": features[name].icc.median()}
        out = {"feature_f": lambda: feature_batch_tests(data, b, cov),
               "feature_scale": lambda: feature_scale_tests(data, b),
               "kruskal": lambda: feature_rank_tests(data, b)}[name]()
        features[name] = out
        return {"features_below_q05": (out.bh_q.dropna() < 0.05).mean()}

    unadjusted = {"silhouette", "gpca", "kruskal", "energy", "lisi", "knn_rejection", "feature_scale", "classifier",
                  "anosim", "mmd"}
    for name in methods:
        notes = ["not adjusted for protected covariates"] if protected and name in unadjusted else []
        if name == "feature_scale" and b.value_counts().min() < 10:
            notes.append("often wrong with fewer than ten samples in a batch")
        note = "; ".join(notes)
        try:
            for metric, value in dict(run(name)).items():
                rows.append((name, metric, float(value), "ok" if np.isfinite(value) else "undefined", note))
        except ValueError as exc:
            rows.append((name, None, np.nan, "ineligible", str(exc)))
    table = pd.DataFrame(rows, columns=["method", "metric", "value", "status", "note"])
    wide = pd.concat(features, axis=1) if features else pd.DataFrame(index=data.columns)
    return Detection(table, wide, design, dict(batch=batch, protected=protected, permutations=permutations,
                                               seed=seed, alpha=alpha))
