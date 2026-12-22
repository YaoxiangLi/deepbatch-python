"""Corrections that estimate unknown unwanted factors from the data."""
import numpy as np

from ._table import CORRECT_METHODS


def _ruvg(x, controls, k):
    """Remove k factors estimated from control features (RUVg on a log scale)."""
    c = x[:, controls]
    u, s, _ = np.linalg.svd(c - c.mean(0), full_matrices=False)
    k = min(k, int((s > s[0] * 1e-10).sum()))
    w = u[:, :k]
    return x - w @ np.linalg.lstsq(w, x - x.mean(0), rcond=None)[0]


def _eigenms(x, model, *, permutations=100, seed=0):
    """EigenMS: remove significant eigen-trends of the residuals after the protected covariates."""
    n = len(x)
    resid = x - model @ (np.linalg.pinv(model) @ x)

    def share(m):
        s = np.linalg.svd(m - m.mean(0), compute_uv=False) ** 2
        return s / s.sum()

    rng = np.random.default_rng(seed)
    seen = share(resid)
    higher = sum((share(rng.permuted(resid, axis=0)) > seen).astype(float) for _ in range(permutations))
    k = int((np.maximum.accumulate(higher / permutations) <= 0.05).sum())
    if k == 0:
        return x.copy(), 0
    if k >= n - model.shape[1]:
        raise ValueError("'eigenms' found too many trends for this number of samples.")
    trends = np.linalg.svd(resid, full_matrices=False)[0][:, :k]
    return x - trends @ (trends.T @ resid), k


def _local_fdr(p):
    """Local false discovery rate of p-values on the probit scale."""
    from scipy.stats import gaussian_kde, norm
    pi0 = min(1, (p >= 0.8).mean() / 0.2)
    z = norm.ppf(np.clip(p, 1e-8, 1 - 1e-8))
    sd = z.std(ddof=1)
    spread = min(sd, np.subtract(*np.percentile(z, [75, 25])) / 1.34) or sd
    width = 1.5 * 0.9 * spread * len(z) ** -0.2
    grid = np.linspace(z.min() - 3 * width, z.max() + 3 * width, 512)
    density = np.interp(z, grid, gaussian_kde(z, width / sd)(grid))
    fdr = np.minimum(1, pi0 * norm.pdf(z) / density)
    rank = np.argsort(p, kind="stable")
    out = np.empty_like(fdr)
    out[rank] = np.maximum.accumulate(fdr[rank])
    return out


def _hidden_count(resid, model, permutations, rng):
    """Number of residual factors stronger than in permuted data (Buja and Eyuboglu)."""
    hat = model @ np.linalg.pinv(model)
    size = min(resid.shape) - int(np.ceil(np.trace(hat) - 1e-8))
    if size < 2:
        raise ValueError("Too few samples for this many protected covariates.")

    def share(m):
        s = np.linalg.svd(m, compute_uv=False)[:size] ** 2
        return s / s.sum()

    seen, higher = share(resid), np.zeros(size)
    for _ in range(permutations):
        null = rng.permuted(resid, axis=0)
        higher += share(null - hat @ null) >= seen
    return int((np.maximum.accumulate(higher / permutations) <= 0.1).sum())


def _sva(x, model, *, permutations=20, rounds=5, seed=0):
    """Iteratively reweighted surrogate variable analysis, after sva::sva.

    Returns the data without the hidden factors, and the number of factors.
    """
    from scipy.stats import f as f_dist
    n = len(x)
    hat = model @ np.linalg.pinv(model)
    resid = x - hat @ x
    k = _hidden_count(resid, model, permutations, np.random.default_rng(seed))
    if k == 0:
        return x.copy(), 0
    if n - model.shape[1] - k < 1:
        raise ValueError("'sva' found too many hidden factors for this number of samples.")

    def test(full, null):
        rss = [((x - m @ (np.linalg.pinv(m) @ x)) ** 2).sum(0) for m in (full, null)]
        df = full.shape[1] - null.shape[1], n - full.shape[1]
        return f_dist.sf((rss[1] - rss[0]) / df[0] / np.maximum(rss[0] / df[1], 1e-300), *df)

    flat = np.ones((n, 1))
    factors = np.linalg.svd(resid, full_matrices=False)[0][:, :k]
    for _ in range(rounds):
        biology = 1 - _local_fdr(test(np.hstack((model, factors)), np.hstack((flat, factors))))
        hidden = 1 - _local_fdr(test(np.hstack((flat, factors)), flat))
        weighted = x * (hidden * (1 - biology))
        factors = np.linalg.svd(weighted - weighted.mean(0), full_matrices=False)[0][:, :k]
    beta = np.linalg.pinv(np.hstack((model, factors))) @ x
    return x - factors @ beta[model.shape[1]:], k


@CORRECT_METHODS.add("eigenms", "Remove residual eigen-trends (EigenMS)")
def _run_eigenms(s, permutations=100, seed=0):
    y, found = _eigenms(s.x, s.biology("eigenms", "a trend"), permutations=permutations, seed=seed)
    s.notes.append(f"Removed {found} trend{'s' * (found != 1)}. Tests between groups on these values will look too "
                   "significant, because the trends were estimated from the same data." if found else
                   "No significant trends were found, so the data are unchanged.")
    return y


@CORRECT_METHODS.add("sva", "Remove estimated hidden factors (surrogate variable analysis)")
def _run_sva(s, permutations=20, rounds=5, seed=0):
    y, found = _sva(s.x, s.biology("sva", "a hidden factor"), permutations=permutations, rounds=rounds, seed=seed)
    s.notes.append(f"Removed {found} estimated hidden factor{'s' * (found != 1)}." if found else
                   "No hidden factors were found, so the data are unchanged.")
    return y


@CORRECT_METHODS.add("ruvg", "Remove factors estimated from control features")
def _run_ruvg(s, controls=None, k=2):
    if controls is None or not len(controls):
        raise ValueError("'ruvg' needs `controls`: features that should not differ between biological groups.")
    idx = s.data.columns.get_indexer(controls)
    if (idx < 0).any():
        raise ValueError("Some control features are not in the data.")
    return _ruvg(s.x, idx, k)
