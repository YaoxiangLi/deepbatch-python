"""Further views of batch effects: ANOSIM, MMD, variance components, missing values, unusual samples and raw counts."""
from dataclasses import dataclass
import itertools

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import chi2, rankdata, t as t_dist

from .model import _align, _labels, _matrix


def _permuted(statistic, codes, permutations, seed):
    """Statistic of the labels and its p-value when labels are exchanged between all samples."""
    if permutations < 1:
        raise ValueError("Supply a positive permutation count.")
    rng, value = np.random.default_rng(seed), statistic(codes)
    hits = sum(statistic(rng.permutation(codes)) >= value - 1e-12 for _ in range(permutations))
    return value, (1 + hits) / (1 + permutations)


def _codes(data, batch, least=1):
    codes, levels = pd.factorize(_labels(batch, data.index))
    if len(levels) < 2 or np.bincount(codes).min() < least:
        raise ValueError(f"Supply at least two batches with {least} or more samples each.")
    return codes


def _blocks(gram, codes):
    """Sums of a sample-by-sample matrix within and between batches."""
    z = (codes[:, None] == np.arange(codes.max() + 1)).astype(float)
    return z.T @ gram @ z


def anosim_test(data, batch, *, permutations=999, seed=0):
    """ANOSIM (Clarke 1993) on Euclidean distances: 1 if every batch is closer to itself than to others, 0 if not."""
    codes = _codes(data, batch)
    x = _matrix(data)
    n, rows = len(x), np.triu_indices(len(x), 1)
    size = np.bincount(codes)
    pairs, inside = n * (n - 1) / 2, (size * (size - 1) / 2).sum()
    if not inside:
        raise ValueError("ANOSIM needs a batch with at least two samples.")
    rank = np.zeros((n, n))
    rank[rows] = rankdata(cdist(x, x)[rows].round(12))
    rank, total = rank + rank.T, pairs * (pairs + 1) / 2

    def statistic(c):
        within = np.trace(_blocks(rank, c)) / 2
        return ((total - within) / (pairs - inside) - within / inside) / (pairs / 2)

    value, p = _permuted(statistic, codes, permutations, seed)
    return {"anosim_r": value, "p_value": p}


def mmd_test(data, batch, *, permutations=999, seed=0):
    """Maximum mean discrepancy (Gretton et al. 2012): any difference between the distributions of the batches.

    The kernel is Gaussian and as wide as the median distance. With more than two batches, the unbiased squared
    MMD is averaged over all pairs.
    """
    codes = _codes(data, batch, 2)
    x = _matrix(data)
    d = cdist(x, x, "sqeuclidean")
    width = np.median(d[np.triu_indices(len(x), 1)])
    if width <= 0:
        raise ValueError("Most samples are identical, so MMD has no width for its kernel.")
    kernel, size = np.exp(-d / (2 * width)), np.bincount(codes)
    np.fill_diagonal(kernel, 0)
    count = np.outer(size, size) - np.diag(size)
    upper = np.triu_indices(len(size), 1)

    def statistic(c):
        m = _blocks(kernel, c) / count
        own = np.diag(m)
        return (own[:, None] + own - 2 * m)[upper].mean()

    value, p = _permuted(statistic, codes, permutations, seed)
    return {"mmd2": value, "p_value": p}


def _components(y, effects):
    """REML variance components of one random intercept per effect, as shares; the last is the residual.

    Fisher scoring. An effect at zero stays there only while the slope says so.
    """
    n = len(y)
    z = np.hstack([*effects, np.eye(n)])
    start = np.cumsum([0] + [e.shape[1] for e in effects])

    def state(v):
        inverse = np.linalg.inv((z * np.repeat(v, np.diff(np.append(start, z.shape[1])))) @ z.T)
        one = inverse.sum(axis=0)
        p = inverse - np.outer(one, one) / one.sum()
        return np.log(one.sum()) - np.linalg.slogdet(inverse)[1] + y @ p @ y, p

    v = np.full(len(effects) + 1, y.var(ddof=1) / (len(effects) + 1))
    floor = np.append(np.zeros(len(effects)), 1e-8 * y.var())
    value, p = state(v)
    for _ in range(200):
        g = z.T @ p @ z
        slope = np.add.reduceat((z.T @ (p @ y)) ** 2 - np.diag(g), start)
        info = np.add.reduceat(np.add.reduceat(g ** 2, start, axis=0), start, axis=1)
        free = (v > floor) | (slope > 0)
        step = np.zeros(len(v))
        step[free] = np.linalg.lstsq(info[np.ix_(free, free)], slope[free], rcond=1e-10)[0]
        for half in 0.5 ** np.arange(30):
            new = np.maximum(v + half * step, floor)
            after, q = state(new)
            if after < value:
                break
        else:
            break
        gain, v, value, p = value - after, new, after, q
        if gain < 1e-11:
            break
    return v / v.sum()


def pvca(data, obs, *, batch="batch", protected=(), threshold=0.6, interactions=True):
    """Principal variance component analysis (Li et al. 2009): share of the variation that each factor explains.

    Principal components of the correlation between samples are kept until they explain the given share of the
    variation (threshold), at least three. A model with one random effect per factor, and per pair of factors, splits
    each of them. The shares are averaged with the size of the components as weights and add up to one.
    """
    protected = [protected] if isinstance(protected, str) else list(protected)
    names = list(dict.fromkeys([batch, *protected]))
    lost = set(names) - set(obs)
    if lost:
        raise ValueError(f"Columns not found in obs: {', '.join(sorted(lost))}.")
    if "residual" in names:
        raise ValueError("Rename the column 'residual', because the result uses this name.")
    x, n = _matrix(data), len(data)
    groups = {}
    for name in names:
        code = pd.factorize(obs.loc[data.index, name])[0]
        if (code < 0).any():
            raise ValueError(f"The column '{name}' has missing values.")
        if not 1 < code.max() + 1 < n:
            raise ValueError(f"'{name}' needs at least two values, and one of them in several samples. Group numeric "
                             "covariates into classes first.")
        groups[name] = code
    if interactions:
        for a, b in itertools.combinations(names, 2):
            code = pd.factorize(groups[a] * n + groups[b])[0]
            if code.max() + 1 < n:
                groups[f"{a}:{b}"] = code
    value, vector = np.linalg.eigh(np.corrcoef(x - x.mean(axis=0)))
    value, vector = np.maximum(value[::-1], 0), vector[:, ::-1]
    share = value / value.sum()
    keep = min(max(3, int((np.append(0, share.cumsum()[:-1]) <= threshold).sum())), n - 1)
    effects = [(c[:, None] == np.arange(c.max() + 1)).astype(float) for c in groups.values()]
    parts = np.array([_components(vector[:, i], effects) for i in range(keep)])
    return pd.Series(share[:keep] @ parts / share[:keep].sum(), [*groups, "residual"], name="share")


@dataclass
class MissingTest:
    """features: one test per feature. overall: share of features below q 0.05 and one p-value for the whole table."""
    features: pd.DataFrame
    overall: pd.Series


def missing_by_batch(data, obs, *, batch="batch", protected=(), permutations=999, seed=0):
    """Is a value missing more often in some batches?

    data: measured values before imputation, with NaN where a value is missing. Each feature gets a
    Cochran-Mantel-Haenszel test, which compares batches within groups of the protected covariates. The overall test
    exchanges batch labels within these groups.
    """
    from .detection import _strata, bh
    protected = [protected] if isinstance(protected, str) else list(protected)
    codes, levels = pd.factorize(_labels(obs[batch], data.index))
    if len(levels) < 2 or permutations < 1:
        raise ValueError("Supply at least two batches and a positive permutation count.")
    gone = np.isnan(_matrix(data, allow_missing=True)).astype(float)
    if not gone.any():
        raise ValueError("The table has no missing values. Supply the values before imputation.")
    strata = _strata(_align(obs[protected], data.index) if protected else None, data.index)
    member = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    member = [i for i in member if len(np.unique(codes[i])) > 1]
    if not member:
        raise ValueError("Batch and the protected covariates are fully confounded.")

    def statistic(c):
        seen, var = 0, 0
        for i in member:
            z = (c[i][:, None] == np.arange(1, len(levels))).astype(float)
            share, lost, n = z.mean(axis=0), gone[i].sum(axis=0), len(i)
            seen = seen + z.T @ gone[i] - np.outer(share, lost)
            var = var + (lost * (n - lost) / (n - 1))[:, None, None] * (np.diag(share) - np.outer(share, share))
        return np.einsum("if,fij,jf->f", seen, np.linalg.pinv(var, hermitian=True), seen), var

    value, var = statistic(codes)
    df = np.linalg.matrix_rank(var, hermitian=True)
    p = np.where(df > 0, chi2.sf(value, np.maximum(df, 1)), np.nan)
    rng, hits = np.random.default_rng(seed), 0
    for _ in range(permutations):
        c = codes.copy()
        for i in member:
            c[i] = c[rng.permutation(i)]
        hits += statistic(c)[0].mean() >= value.mean() - 1e-12
    shares = pd.DataFrame({f"missing_{v}": gone[codes == k].mean(axis=0) for k, v in enumerate(levels)}, data.columns)
    table = pd.DataFrame({"missing": gone.mean(axis=0), "statistic": np.where(df > 0, value, np.nan), "p_value": p,
                          "bh_q": bh(p)}, data.columns).join(shares)
    q = table.bh_q.dropna()
    return MissingTest(table, pd.Series({"features_below_q05": (q < 0.05).mean() if len(q) else np.nan,
                                         "p_value": (1 + hits) / (1 + permutations)}))


def outlier_samples(data, obs, *, batch="batch", protected=(), alpha=0.05):
    """Samples that are unusual within their own batch.

    Every feature is compared with its median in the batch (and in the group of the protected covariates, when
    every batch holds five or more samples of each group it has). A sample can stand out by its level (mean of the middle half of the
    differences), its spread (interquartile range) or its distance (root mean square, which a few extreme features raise). Scores are robust
    z values; a sample is unusual if one of them passes the threshold. In simulated clean studies, 4% to 11% had such
    a sample at the default alpha, and up to 20% when one source of variation dominated. Only clear outliers are found, and strong biology that is not named in protected
    can look unusual.
    """
    from .detection import _strata
    protected = [protected] if isinstance(protected, str) else list(protected)
    codes, x = pd.factorize(_labels(obs[batch], data.index))[0], _matrix(data, allow_missing=True)
    if np.bincount(codes).min() < 5:
        raise ValueError("Every batch needs at least five samples to tell what is usual in it.")
    if (np.isfinite(x).sum(axis=1) < 10).any():
        raise ValueError("Every sample needs at least ten measured values.")
    cell = codes * 0
    if protected:
        cell = _strata(_align(obs[protected], data.index), data.index)
    cell = pd.factorize(pd.Series(codes * (cell.max() + 1) + cell))[0]
    if np.bincount(cell).min() < 5:
        cell = codes
    y = pd.DataFrame(x)
    r = (y - y.groupby(cell).transform("median")).to_numpy()
    low, high = np.nanpercentile(r, [25, 75], axis=1)
    # The median would often be exactly zero, because some samples are the median of their batch.
    level = np.nanmean(np.where((r >= low[:, None]) & (r <= high[:, None]), r, np.nan), axis=1)
    score = pd.DataFrame({"level": level, "spread": np.log(np.maximum(high - low, 1e-300)),
                          "distance": np.log(np.maximum(np.sqrt(np.nanmean(r ** 2, axis=1)), 1e-300))})
    gap = score - score.groupby(cell).transform("median")
    n, own = len(x), np.bincount(cell)[cell]
    # The median of few samples lies close to them, so their differences look too small.
    size = gap.abs() / np.sqrt(1 - 1 / own)[:, None]
    width = 1.4826 * size.median()
    # One strong source of variation gives spread and distance a long upper tail.
    for k in ("spread", "distance"):
        width[k] = max(width[k], 1.4826 * size[k][gap[k] > 0].median()) if (gap[k] > 0).any() else width[k]
    z = (gap / width.where(width > 0)).fillna(0).set_axis(data.index)
    # The median absolute deviation is as precise as a standard deviation of 37% of the samples.
    limit = t_dist.isf(alpha / (6 * n), max(1.0, 0.37 * (n - cell.max() - 1)))
    out = z.abs() > limit
    out["distance"] = z.distance > limit
    reason = [", ".join(k for k in out if out.loc[i, k]) for i in out.index]
    return z.assign(threshold=limit, unusual=out.any(axis=1), reason=reason)


def _tmm(x):
    """Library sizes scaled by the trimmed mean of M values (Robinson and Oshlack 2010), samples in rows."""
    size = x.sum(axis=1)
    if (size <= 0).any():
        raise ValueError("Every sample needs counts.")
    share = x / size[:, None]
    upper = np.quantile(share[:, share.any(axis=0)], 0.75, axis=1)
    ref = np.argmin(abs(upper - upper.mean())) if np.median(upper) > 1e-20 else np.argmax(np.sqrt(x).sum(axis=1))
    factor = np.ones(len(x))
    for i in range(len(x)):
        use = (x[i] > 0) & (x[ref] > 0)
        a, b = share[i, use], share[ref, use]
        m, level = np.log2(a / b), np.log2(a * b) / 2
        if not use.any() or abs(m).max() < 1e-6:
            continue
        n, var = len(m), (1 - a) / x[i, use] + (1 - b) / x[ref, use]
        cut_m, cut_a = int(n * 0.3) + 1, int(n * 0.05) + 1
        rank_m, rank_a = rankdata(m), rankdata(level)
        keep = (rank_m >= cut_m) & (rank_m <= n + 1 - cut_m) & (rank_a >= cut_a) & (rank_a <= n + 1 - cut_a)
        if keep.any():
            factor[i] = 2 ** np.average(m[keep], weights=1 / var[keep])
    return size * factor / np.exp(np.log(factor).mean())


def count_batch_tests(counts, obs, *, batch="batch", protected=()):
    """Test of batch for every gene on raw counts: quasi-likelihood F tests of edgeR, through InMoose.

    The model holds the protected covariates. The R package calls edgeR itself.
    """
    from .design import _encode, check_design
    from .detection import bh
    from .integration import _module
    edge, patsy = _module("inmoose.edgepy", "counts"), _module("patsy", "counts")
    protected = [protected] if isinstance(protected, str) else list(protected)
    x = _matrix(counts)
    if (x < 0).any() or (x != np.floor(x)).any():
        raise ValueError("These tests need raw, nonnegative integer counts.")
    b = _labels(obs[batch], counts.index)
    cov = obs.loc[counts.index, protected] if protected else None
    if check_design(b, cov).status == "confounded":
        raise ValueError("Batch and the protected covariates are fully confounded.")
    base = np.ones((len(x), 1)) if cov is None else np.column_stack((np.ones(len(x)), _encode(cov)))
    codes = pd.factorize(b)[0]
    design = np.column_stack((base, codes[:, None] == np.arange(1, codes.max() + 1))).astype(float)
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Some protected covariates say the same thing. Leave one of them out.")
    keep = x.sum(axis=0) > 0
    offset = np.log(_tmm(x))
    y, matrix = counts.loc[:, keep].T.astype(float), patsy.DesignMatrix(design)
    common = edge.estimateGLMCommonDisp(y, design=matrix, offset=offset)
    fit = edge.glmQLFTest(edge.glmQLFit(y, design=matrix, dispersion=common, offset=offset),
                          coef=list(range(base.shape[1], design.shape[1])))
    out = pd.DataFrame(np.nan, counts.columns, ["F", "p_value"])
    out.loc[keep] = np.column_stack((fit["stat"], fit["pvalue"]))
    return out.assign(bh_q=bh(out.p_value))
