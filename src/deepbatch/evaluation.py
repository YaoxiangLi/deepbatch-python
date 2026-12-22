"""Evaluation on independent, labeled samples. All matrices are samples by features."""
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import f, rankdata

from .model import _labels, _matrix, fit_batch


def adaptive_location_test(data, batch, *, strata=None, permutations=999, seed=0):
    """Dense/sparse omnibus permutation test for two batches of independent samples.

    Under the joint null, batch labels must be exchangeable within each stratum.
    Both batches must be represented in every supplied stratum. The statistic
    uses squared, within-stratum-adjusted feature/batch correlations. The sum
    emphasizes widespread shifts and the maximum emphasizes localized shifts.
    """
    x = _matrix(data)
    b, levels = pd.factorize(_labels(batch, data.index))
    if len(levels) != 2 or not isinstance(permutations, (int, np.integer)) or permutations < 1:
        raise ValueError("Supply exactly two batches and a positive permutation count.")
    groups = (np.zeros(len(b), dtype=int) if strata is None else
              pd.factorize(_labels(strata, data.index))[0])
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    if any(np.unique(b[idx]).size < 2 for idx in blocks):
        raise ValueError("Both batches must occur in each exchangeability stratum.")
    if len(b) <= len(blocks) + 1:
        raise ValueError("Insufficient independent observations.")
    residual = x.copy()
    labels = b.astype(float)
    for idx in blocks:
        residual[idx] -= residual[idx].mean(axis=0)
        labels[idx] -= labels[idx].mean()
    lengths = np.linalg.norm(residual, axis=0)
    usable = lengths > np.finfo(float).eps * np.linalg.norm(x, axis=0) * len(x)
    if not usable.any():
        raise ValueError("No feature varies within strata.")
    features = residual[:, usable] / lengths[usable]
    labels /= np.linalg.norm(labels)
    rng = np.random.default_rng(seed)
    statistics = np.empty((permutations + 1, 2))
    # Bound temporary memory for wide omics matrices.
    for start in range(0, len(statistics), 32):
        count = min(32, len(statistics) - start)
        draws = np.tile(labels, (count, 1))
        first = int(start == 0)  # row zero is always the observed arrangement
        for row in draws[first:]:
            for idx in blocks:
                row[idx] = rng.permutation(labels[idx])
        squared = (draws @ features) ** 2
        statistics[start:start+count, 0] = squared.sum(axis=1)
        statistics[start:start+count, 1] = squared.max(axis=1)
    # Include the observation, treat ties conservatively, and rank each draw
    # by its own best component to account for searching both components.
    ranks = rankdata(-np.round(statistics, 12), axis=0, method="max")
    best = ranks.min(axis=1)
    return pd.Series({"dense_p": ranks[0, 0] / len(best), "sparse_p": ranks[0, 1] / len(best),
                      "omnibus_p": np.mean(best <= best[0])})


def feature_batch_tests(data, batch, protected=None):
    """Partial F tests of all fixed batch coefficients, with BH across testable features."""
    fit = fit_batch(data, batch, protected)
    r2 = fit.features.partial_r2.to_numpy()
    batch_df = len(fit.offsets) - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = (r2 / (1 - r2)) * fit.residual_df / batch_df
    p = f.sf(statistic, batch_df, fit.residual_df)
    order = np.flatnonzero(np.isfinite(p))
    order = order[np.argsort(p[order])]
    adjusted = np.full(len(p), np.nan)
    ranked = p[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return pd.DataFrame({"partial_r2": r2, "F": statistic, "p_value": p,
                         "bh_q": adjusted}, index=data.columns)


def silhouette(data, labels, *, chunk_size=256):
    """Per-sample ordinary Euclidean silhouette in [-1,1], singleton score zero."""
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(labels, data.index))
    if not 1 < len(levels) < len(data) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("Supply at least two groups, one replicated group, and positive chunk_size.")
    masks = codes[:, None] == np.arange(len(levels))
    counts = masks.sum(axis=0)
    result = np.zeros(len(x))
    for start in range(0, len(x), chunk_size):
        idx = np.arange(start, min(start + chunk_size, len(x)))
        distances = cdist(x[idx], x)
        sums = distances @ masks
        loc = (np.arange(len(idx)), codes[idx])
        a = sums[loc] / np.maximum(1, counts[codes[idx]] - 1)
        means = sums / counts
        means[loc] = np.inf
        b = means.min(axis=1)
        denominator = np.maximum(a, b)
        valid = (counts[codes[idx]] > 1) & (denominator > 0)
        result[idx[valid]] = (b[valid] - a[valid]) / denominator[valid]
    return pd.Series(result, index=data.index, name="silhouette")


def guided_pca(data, batch, *, permutations=999, seed=0):
    """Centered, unscaled gPCA delta and Monte Carlo test with exchangeable samples."""
    x = _matrix(data)
    codes, levels = pd.factorize(_labels(batch, data.index))
    if len(levels) < 2 or len(levels) == len(x):
        raise ValueError("Supply replicated batches.")
    if not isinstance(permutations, (int, np.integer)) or permutations < 1:
        raise ValueError("permutations must be a positive integer.")
    x = x - x.mean(axis=0)
    largest = np.linalg.svd(x, compute_uv=False)[0] ** 2
    if largest == 0:
        raise ValueError("gPCA requires variation.")
    indicators = codes[:, None] == np.arange(len(levels))

    def delta(labels):
        sums = labels.T @ x
        if np.linalg.norm(sums) <= np.finfo(float).eps * np.sqrt(largest) * len(x):
            return 0.0
        loading = np.linalg.svd(sums, full_matrices=False)[2][0]
        return np.sum((x @ loading) ** 2) / largest

    observed = delta(indicators)
    rng = np.random.default_rng(seed)
    hits = sum(delta(rng.permutation(indicators)) >= observed - 1e-12 for _ in range(permutations))
    return pd.Series({"delta": observed, "p_value": (1 + hits) / (1 + permutations)})


def pc_batch_share(data, batch, protected=None, *, retain=0.9, clip_mad=None):
    """Batch shares in retained PCA scores; optional median/MAD winsorization.

    Full-space, unclipped batch_share_total equals a variance-weighted PCR score
    when batch is the sole predictor. The clipped variant is experimental GVA.
    """
    if not 0 < retain <= 1:
        raise ValueError("retain must be in (0, 1].")
    x = _matrix(data)
    if clip_mad is not None:
        if not np.isfinite(clip_mad) or clip_mad <= 0:
            raise ValueError("clip_mad must be positive and finite.")
        median = np.median(x, axis=0)
        scale = 1.4826 * np.median(np.abs(x - median), axis=0)
        # Features with zero MAD may contain genuine rare signals. Leave them unchanged.
        width = np.where(scale > 0, clip_mad * scale, np.inf)
        x = np.clip(x, median - width, median + width)
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    power = s ** 2
    if not power.sum():
        raise ValueError("PCA requires variation.")
    cumulative = np.cumsum(power) / power.sum()
    k = min(len(s), np.searchsorted(cumulative, retain) + 1)
    scores = pd.DataFrame(u[:, :k] * s[:k], index=data.index)
    fit = fit_batch(scores, batch, protected)
    return pd.concat([fit.global_scores, pd.Series({"retained_fraction": cumulative[k - 1],
                                                   "components": k})])


def qc_metrics(references, study):
    """Feature-wise QC RSD (%) and D-ratio (%), using sample SD on positive-scale intensities."""
    r, y = _matrix(references), _matrix(study)
    if not references.columns.equals(study.columns) or min(len(r), len(y)) < 2:
        raise ValueError("Supply matching features and at least two samples per set.")
    if (r < 0).any() or (y < 0).any():
        raise ValueError("Use nonnegative intensity-scale data.")
    sd = r.std(axis=0, ddof=1)
    def percent(denominator):
        return np.divide(100 * sd, denominator, out=np.full_like(sd, np.nan), where=denominator > 0)
    return pd.DataFrame({"qc_rsd_pct": percent(r.mean(axis=0)),
                         "d_ratio_pct": percent(y.std(axis=0, ddof=1))}, index=references.columns)


def reference_contrast(data, batch, reference_data, reference_batch, *, target, baseline,
                       protected=None):
    """Experimental combination of study and common-reference contrasts by inverse variance.

    Independent reference measurements and a transferable additive shift are required.
    Returns competing estimates in assay units for the same target-minus-baseline contrast.
    """
    fit = fit_batch(data, batch, protected)
    study = fit.batch_contrast(target, baseline)
    x = _matrix(reference_data)
    if not reference_data.columns.equals(data.columns):
        raise ValueError("Reference features must match the study features in order.")
    ref = _labels(reference_batch, reference_data.index)
    a, b = x[ref.to_numpy() == target], x[ref.to_numpy() == baseline]
    if min(len(a), len(b)) < 2:
        raise ValueError("Each target/reference batch needs at least two reference measurements.")
    reference = a.mean(axis=0) - b.mean(axis=0)
    v_ref = a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b)
    v_study = study.standard_error.to_numpy() ** 2
    total = v_ref + v_study
    w = np.divide(v_study, total, out=np.full_like(total, 0.5), where=total > 0)
    combined = (1 - w) * study.estimate + w * reference
    return pd.DataFrame({"study": study.estimate, "reference_mean": reference,
                         "reference_median": np.median(a, axis=0) - np.median(b, axis=0),
                         "combined": combined, "reference_weight": w}, index=data.columns)


def evaluate(matrix, obs, *, protected=(), methods=("variance", "pc", "silhouette", "adaptive"),
             permutations=199, seed=0):
    """Tidy scalar diagnostics. Ineligible designs retain their reason in the output."""
    batch = _labels(obs.batch, matrix.index)
    obs = obs.loc[matrix.index]
    cov = obs[list(protected)] if protected else None
    strata = (pd.Series(list(cov.itertuples(index=False, name=None)), index=obs.index)
              if protected else None)
    rows = []
    for method in methods:
        start = perf_counter()
        try:
            if method == "variance":
                result = fit_batch(matrix, batch, cov).global_scores
            elif method in ("pc", "robust_pc"):
                result = pc_batch_share(matrix, batch, cov, clip_mad=4 if method=="robust_pc" else None)
            elif method == "silhouette":
                result = {"mean_silhouette": silhouette(matrix, batch).mean()}
            elif method == "feature_f":
                if "subject" in obs and obs.subject.duplicated().any():
                    raise ValueError("Feature F tests require independent rows; aggregate visits first.")
                q = feature_batch_tests(matrix, batch, cov).bh_q.dropna()
                result = {"bh_discovery_fraction": (q<.05).mean()}
            elif method in ("adaptive", "guided_pca"):
                if "subject" in obs and obs.subject.duplicated().any():
                    raise ValueError("Permutation requires independent rows; aggregate visits first.")
                if method == "guided_pca" and protected:
                    raise ValueError("Guided PCA uses unrestricted label permutations.")
                result = (guided_pca(matrix, batch, permutations=permutations, seed=seed)
                          if method == "guided_pca" else adaptive_location_test(
                              matrix, batch, strata=strata, permutations=permutations, seed=seed))
            else:
                raise KeyError(f"Unknown evaluation method {method}")
            duration = perf_counter()-start
            for metric, value in result.items():
                ok = np.isfinite(value)
                rows.append((method, metric, value, duration, "ok" if ok else "undefined",
                             "" if ok else "No estimable variation."))
        except ValueError as exc:
            rows.append((method, None, np.nan, perf_counter()-start, "ineligible", str(exc)))
    return pd.DataFrame(rows, columns=["method","metric","estimate","seconds","status","reason"])

