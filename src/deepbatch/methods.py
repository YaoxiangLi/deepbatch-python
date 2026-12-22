"""Batch-correction methods behind a single `correct` call."""
import contextlib
from dataclasses import dataclass, field
import io

import numpy as np
import pandas as pd

from scipy.special import digamma, polygamma

from .correction import fit_correction
from .design import _encode, check_design
from .model import _labels, _matrix, fit_batch


@dataclass
class CorrectionResult:
    """Corrected matrix with everything needed to audit or report it."""
    matrix: pd.DataFrame
    before: pd.DataFrame
    obs: pd.DataFrame
    method: str
    reason: str
    design: object
    warnings: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    def __repr__(self):
        return (f"<CorrectionResult: {self.method}, {self.matrix.shape[0]} samples x "
                f"{self.matrix.shape[1]} features, design={self.design.status}>")


def _codes(batch, index):
    return pd.factorize(_labels(batch, index))


def _center(x, codes, how):
    out = x.copy()
    stat = np.mean if how == "mean" else np.median
    target = stat(x, axis=0)
    for i in np.unique(codes):
        out[codes == i] += target - stat(x[codes == i], axis=0)
    return out


def _zscore(x, codes):
    out = x.copy()
    grand = x.mean(0)
    n = np.bincount(codes)
    if n.min() < 2:
        raise ValueError("Scaling needs at least two samples per batch.")
    var = np.stack([x[codes == i].var(0, ddof=1) for i in range(len(n))])
    pooled = np.sqrt(((n - 1)[:, None] * var).sum(0) / (n - 1).sum())
    for i in range(len(n)):
        sd = np.sqrt(var[i])
        ratio = np.divide(pooled, sd, out=np.ones_like(sd), where=sd > 0)
        out[codes == i] = (x[codes == i] - x[codes == i].mean(0)) * ratio + grand
    return out


def _quantile(x):
    """Quantile-normalise samples to the mean distribution, averaging ties."""
    target = np.sort(x, axis=1).mean(0)
    out = np.empty_like(x)
    for i, row in enumerate(x):
        order = np.argsort(row, kind="stable")
        _, inverse, count = np.unique(row, return_inverse=True, return_counts=True)
        sums = np.bincount(inverse[order], target)
        out[i] = (sums / count)[inverse]
    return out


def _ruvg(x, controls, k):
    """Remove k factors estimated from control features (RUVg on a log scale)."""
    c = x[:, controls]
    u, s, _ = np.linalg.svd(c - c.mean(0), full_matrices=False)
    k = min(k, int((s > s[0] * 1e-10).sum()))
    w = u[:, :k]
    return x - w @ np.linalg.lstsq(w, x - x.mean(0), rcond=None)[0]


def _serrf(x, codes, ref, order, *, neighbors=10, trees=200, seed=0, jobs=1):
    """Random-forest QC correction after the published SERRF description.

    In each batch, the systematic error of a feature is predicted from the
    features it correlates with most, plus run order. The forest is trained on
    QC injections only. Predictors are standardised separately for QC and study
    samples, because the two differ in biological composition.
    """
    try:
        from joblib import Parallel, delayed
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as exc:
        raise ImportError("SERRF needs scikit-learn: pip install 'deepbatch[ms]'.") from exc
    out = x.copy()
    target = x[ref].mean(0)
    neighbors = min(neighbors, x.shape[1] - 1)

    def scale(m):
        sd = m.std(0)
        return (m - m.mean(0)) / np.where(sd > 0, sd, 1)

    def fit(y, train, new):
        forest = RandomForestRegressor(trees, min_samples_leaf=3, oob_score=True, random_state=seed, n_jobs=1)
        forest.fit(train, y - y.mean())
        # Out-of-bag predictions keep the precision of the QC samples honest.
        return forest.oob_prediction_, forest.predict(new)

    for i in np.unique(codes):
        q, s = np.flatnonzero((codes == i) & ref), np.flatnonzero((codes == i) & ~ref)
        if len(q) < 8:
            raise ValueError("SERRF needs at least eight QC samples in every batch.")
        if len(s) < 3:
            raise ValueError("SERRF needs at least three study samples in every batch.")
        zq, zs = scale(x[q]), scale(x[s])
        # Neighbours must track the feature in both QC and study samples.
        shared = np.minimum(np.abs(zq.T @ zq) / len(q), np.abs(zs.T @ zs) / len(s))
        np.fill_diagonal(shared, -1)
        when = (order - order[q].mean()) / max(order[q].std(), 1e-12)
        top = np.argpartition(-shared, neighbors - 1, axis=1)[:, :neighbors]
        found = Parallel(jobs)(delayed(fit)(x[q, j], np.column_stack((zq[:, top[j]], when[q])),
                                            np.column_stack((zs[:, top[j]], when[s]))) for j in range(x.shape[1]))
        for j, (own, new) in enumerate(found):
            out[q, j] = x[q, j] - own - x[q, j].mean() + target[j]
            out[s, j] = x[s, j] - new - x[q, j].mean() + target[j]
    return out


def _qc_spline(x, codes, ref, order):
    """Cubic smoothing spline through the QC samples of each batch.

    The smoothness of every feature is chosen by leave-one-out error. Beyond the
    first and last QC sample the curve is held flat, because extending it can add
    more error than it removes.
    """
    from scipy.interpolate import CubicSpline
    out = x.copy()
    level = np.median(x, 0)
    for i in np.unique(codes):
        q, rows = np.flatnonzero((codes == i) & ref), np.flatnonzero(codes == i)
        t, inverse, count = np.unique(order[q], return_inverse=True, return_counts=True)
        n = len(t)
        if n < 5:
            raise ValueError("'qc_spline' needs QC samples at five or more run orders in every batch.")
        span = t[-1] - t[0]
        u, new = (t - t[0]) / span, (order[rows] - t[0]) / span
        y = np.zeros((n, x.shape[1]))
        np.add.at(y, inverse, x[q])
        y /= count[:, None]
        # Roughness penalty of a natural cubic spline with knots at u.
        h = np.diff(u)
        d = np.zeros((n, n - 2))
        r = np.zeros((n - 2, n - 2))
        j = np.arange(n - 2)
        d[j, j], d[j + 1, j], d[j + 2, j] = 1 / h[:-1], -1 / h[:-1] - 1 / h[1:], 1 / h[1:]
        r[j, j] = (h[:-1] + h[1:]) / 3
        r[j[1:], j[:-1]] = r[j[:-1], j[1:]] = h[1:-1] / 6
        rough, basis = np.linalg.eigh(d @ np.linalg.solve(r, d.T))
        rough = np.maximum(rough, 0)
        coef = basis.T @ y
        best, fitted = np.full(x.shape[1], np.inf), y.copy()
        for penalty in np.logspace(-9, 3, 73):
            keep = 1 / (1 + penalty * rough)
            leverage = (basis ** 2 * keep).sum(1)
            if leverage.max() > 0.999:
                continue
            f = basis @ (keep[:, None] * coef)
            error = (((y - f) / (1 - leverage)[:, None]) ** 2).mean(0)
            better = error < best
            best[better], fitted[:, better] = error[better], f[:, better]
        curve = CubicSpline(u, fitted, bc_type="natural")
        out[rows] = x[rows] - curve(np.clip(new, 0, 1)) + level
    return out


def _curve_forest(place, y, n, counts, *, node_size=5):
    """Regression forest with one predictor: whole-number positions 0 to n - 1.

    `place` holds the sorted training positions and `counts` (trees x training
    points) how often each point was drawn. Nodes with more than `node_size`
    draws are split. Returns the prediction at every position and the out-of-bag
    prediction at the training positions.
    """
    trees, m = counts.shape
    tree, point = np.nonzero(counts)
    w = counts[tree, point].astype(float)
    centre = y.mean()
    wy = w * (y[point] - centre)
    size = len(w)
    first = np.concatenate(([True], tree[1:] != tree[:-1]))
    cw, cy = np.cumsum(w), np.cumsum(wy)
    while True:
        start = np.flatnonzero(first)
        length = np.diff(np.append(start, size))
        node = np.repeat(np.arange(len(start)), length)
        w0, y0 = cw[start] - w[start], cy[start] - wy[start]
        end = start + length - 1
        total, summed = cw[end] - w0, cy[end] - y0
        left, left_sum = cw - w0[node], cy - y0[node]
        right, right_sum = total[node] - left, summed[node] - left_sum
        last = np.zeros(size, bool)
        last[end] = True
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = left_sum ** 2 / left + right_sum ** 2 / right - (summed ** 2 / total)[node]
        gain[last | (total[node] <= node_size)] = -1
        best = np.maximum.reduceat(gain, start)
        ok = best > 1e-12
        if not ok.any():
            break
        at = np.flatnonzero((gain == best[node]) & ok[node])
        at = at[np.unique(node[at], return_index=True)[1]]
        first[at + 1] = True
    value = summed / total
    # A leaf starts just after the midpoint between two neighbouring draws.
    opens = np.zeros(len(start), int)
    inner = np.flatnonzero(np.append(False, tree[start[1:]] == tree[start[1:] - 1]))
    opens[inner] = (place[point[start[inner]]] + place[point[start[inner] - 1]]) // 2 + 1
    jump = value.copy()
    jump[inner] -= value[inner - 1]
    curve = np.cumsum(np.bincount(opens, jump, n)) / trees
    steps = np.zeros((trees, m + 1))
    np.add.at(steps, (tree[start], np.searchsorted(place, opens)), jump)
    unseen = counts == 0
    own = (np.cumsum(steps[:, :m], 1) * unseen).sum(0) / np.maximum(unseen.sum(0), 1)
    return curve + centre, own + centre


def _whole_run(order, method):
    if not pd.api.types.is_numeric_dtype(order) or order.isna().any() or order.duplicated().any():
        raise ValueError(f"'{method}' follows the whole run, so it needs a complete numeric run order without repeats. "
                         "If the order restarts in every batch, number the samples through all batches first.")


def _qc_rfsc(x, ref, order, *, trees=500, seed=0):
    """QC-RFSC: a random forest of QC intensity on run position, over the whole run."""
    if ref.sum() < 5:
        raise ValueError("'qc_rfsc' needs at least five QC samples.")
    n = len(x)
    rows = np.argsort(order, kind="stable")
    place = np.flatnonzero(ref[rows])
    counts = np.random.default_rng(seed).multinomial(len(place), np.full(len(place), 1 / len(place)), trees)
    out = np.empty_like(x)
    for j in range(x.shape[1]):
        raw = 2 ** x[rows, j]
        drift, own = _curve_forest(place, raw[place] / raw[place].mean(), n, counts)
        # Out-of-bag predictions keep the precision of the QC samples honest.
        drift[place] = own
        out[rows, j] = x[rows, j] - np.log2(drift)
    return out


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


def _joint_rotation(stack, *, tolerance=1e-6, sweeps=1000):
    """Orthogonal W making every W @ M @ W.T as diagonal as possible (Jacobi rotations)."""
    m = stack.copy()
    k = m.shape[1]
    w = np.eye(k)
    for _ in range(sweeps):
        moved = False
        for i in range(k - 1):
            for j in range(i + 1, k):
                a, b = m[:, i, i] - m[:, j, j], m[:, i, j] + m[:, j, i]
                on, off = a @ a - b @ b, 2 * (a @ b)
                angle = 0.5 * np.arctan2(off, on + np.hypot(on, off))
                c, s = np.cos(angle), np.sin(angle)
                if abs(s) <= tolerance:
                    continue
                moved = True
                turn = np.array([[c, s], [-s, c]])
                m[:, [i, j], :] = np.einsum("ab,mbc->mac", turn, m[:, [i, j], :])
                m[:, :, [i, j]] = np.einsum("mcb,ab->mca", m[:, :, [i, j]], turn)
                w[[i, j]] = turn @ w[[i, j]]
        if not moved:
            return w
    raise ValueError("WaveICA did not converge.")


def _independent(x, k):
    """Split a features-by-samples matrix into independent components, x ~ a @ b.T."""
    centred = x - x.mean(0)
    centred = centred - centred.mean(1, keepdims=True)
    u, d, vt = np.linalg.svd(centred, full_matrices=False)
    k = min(k, int((d > d[0] * 1e-10).sum())) if d[0] > 0 else 0
    if k < 2:
        return None
    u, d, v = u[:, :k], d[:k], vt[:k].T
    # Fourth-order cumulants across features.
    p, q = np.tril_indices(k)
    r = np.cov(u.T)
    fourth = np.einsum("tm,ta,tb->mab", u[:, p] * u[:, q], u, u, optimize=True) / len(u)
    cross = r[:, p].T[:, :, None] * r[q][:, None, :]
    stack = fourth - r[p, q][:, None, None] * r - cross - cross.transpose(0, 2, 1)
    stack *= np.where(p == q, 1, np.sqrt(2))[:, None, None]
    w = _joint_rotation(stack)
    a, b = u @ w.T, (v * d) @ w.T
    return a + w @ ((v.T @ x.mean(0)) / d), b + w @ (u.T @ x.mean(1))


def _waveica(x, codes, order, groups=(), *, components=20, cutoff=0.05):
    """WaveICA: drop batch-related independent components at every wavelet scale.

    Ported from the WaveICA R package (MIT, copyright 2021 Kui Deng). Feature
    means are kept as they were. Components also linked to a protected group stay.
    """
    from scipy.stats import f as f_dist
    n = len(x)
    if n < 8:
        raise ValueError("'waveica' needs at least eight samples.")
    place = np.argsort(order, kind="stable")

    def linked(b, label):
        label = np.unique(label[place], return_inverse=True)[1]
        size = np.bincount(label)
        means = np.stack([np.bincount(label, col) / size for col in b.T], 1)
        inside = ((b - means[label]) ** 2).sum(0)
        total = ((b - b.mean(0)) ** 2).sum(0)
        df = len(size) - 1, n - len(size)
        return f_dist.sf((total - inside) / df[0] / (inside / df[1]), *df) < cutoff

    def clean(part):
        split = _independent(part.T, components)
        if split is None:
            return part
        a, b = split
        drop = linked(b, codes)
        for g in groups:
            drop &= ~linked(b, g)
        return part - b[:, drop] @ a[:, drop].T

    smooth, details = x[place], []
    levels = int(np.log2(n))
    for j in range(levels):
        back = np.roll(smooth, 2 ** j, axis=0)
        details.append(clean((smooth - back) / 2))
        smooth = (smooth + back) / 2
    smooth = clean(smooth)
    for j in reversed(range(levels)):
        d = details[j]
        smooth = (d - np.roll(d, -2 ** j, axis=0) + smooth + np.roll(smooth, -2 ** j, axis=0)) / 2
    out = np.empty_like(x)
    out[place] = smooth - smooth.mean(0) + x.mean(0)
    return out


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


def _neuroharmonize(x, batch, cov):
    """ComBat with a smooth curve for every numeric covariate, by neuroHarmonize."""
    curved = [] if cov is None else [c for c in cov if pd.api.types.is_numeric_dtype(cov[c]) and
                                     not pd.api.types.is_bool_dtype(cov[c]) and cov[c].nunique() > 10]
    if not curved:
        raise ValueError("'neuroharmonize' needs a protected numeric covariate with more than ten values, such as "
                         "age. Without one, use 'combat', which gives the same result.")
    try:
        from neuroHarmonize import harmonizationLearn
    except ImportError as exc:
        raise ImportError("'neuroharmonize' needs the neuroHarmonize package: pip install 'deepbatch[imaging]'. It "
                          "asks for NumPy below 2, so a separate environment is safest.") from exc
    table = pd.get_dummies(cov.reset_index(drop=True), drop_first=True, dtype=float)
    smooth = [f"c{i}" for i, c in enumerate(table) if c in curved]
    table.columns = [f"c{i}" for i in range(table.shape[1])]
    table.insert(0, "SITE", batch.astype(str).to_numpy())
    with contextlib.redirect_stdout(io.StringIO()):
        return np.asarray(harmonizationLearn(x.copy(), table, smooth_terms=smooth)[1])


def _cytonorm(x, batch, ref, *, clusters=10):
    """CytoNorm on cells by transformed markers, by cytonormpy."""
    counts = batch[ref].value_counts().reindex(batch.unique(), fill_value=0)
    if counts.min() < 100:
        raise ValueError("'cytonorm' needs at least 100 reference cells in every batch.")
    try:
        import anndata
        import cytonormpy
        from sklearn.cluster import KMeans
    except ImportError as exc:
        raise ImportError("Install the optional dependency first: pip install 'deepbatch[cytometry]'.") from exc
    names = [f"m{i}" for i in range(x.shape[1])]
    b = batch.astype(str).to_numpy()
    # CytoNorm skips clusters with under 50 reference cells in a batch and leaves them as they are.
    for k in range(clusters, 1, -1):
        cells = KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(x[ref])
        if pd.crosstab(cells, b[ref]).to_numpy().min() >= 50:
            break
    else:
        raise ValueError("'cytonorm' found no clusters that hold reference cells from every batch. The batch shift is "
                         "larger than the differences between cell types; remove it with 'limma' or 'ratio' first.")
    obs = pd.DataFrame({"batch": b, "reference": np.where(ref, "ref", "other"),
                        "file_name": [f"{v}_{'ref' if r else 'cells'}" for v, r in zip(b, ref)]},
                       index=[str(i) for i in range(len(x))])
    table = anndata.AnnData(obs=obs, var=pd.DataFrame(index=names), layers={"compensated": x.copy()})
    with contextlib.redirect_stdout(io.StringIO()):
        c = cytonormpy.CytoNorm()
        c.run_anndata_setup(table, channels=names)
        c.add_clusterer(cytonormpy.KMeans(n_clusters=k, random_state=0, n_init=10))
        c.run_clustering(test_cluster_cv=False)
        c.calculate_quantiles()
        c.calculate_splines(goal="batch_mean")
        for files in (~ref, ref):
            f = obs[files].drop_duplicates("file_name")
            if len(f):
                c.normalize_data(file_names=list(f.file_name), batches=list(f.batch), n_jobs=1)
    return np.asarray(table.layers["cyto_normalized"], float), k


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


def shrunken_offsets(data, batch, protected=None):
    """Batch offsets shrunk towards zero, feature by feature (experimental).

    The spread of true shifts, tau2, is estimated for each batch contrast by the
    method of moments. Each offset is multiplied by tau2 / (tau2 + error
    variance), so data with no batch effect are left almost unchanged.
    """
    fit = fit_batch(data, batch, protected)
    offsets = fit.offsets.to_numpy()
    k = len(offsets)
    codes = fit.offsets.index.get_indexer(_labels(batch, data.index))
    weights = np.bincount(codes) / len(codes)
    cov = np.zeros((k, k))
    cov[1:, 1:] = fit._batch_cov
    centre = np.eye(k) - np.outer(np.ones(k), weights)
    unit = np.diag(centre @ cov @ centre.T)[:, None]
    error = unit * fit._noise
    tau2 = np.maximum(0, (offsets ** 2 - error).mean(1, keepdims=True))
    factor = np.divide(tau2, tau2 + error, out=np.zeros_like(error), where=(tau2 + error) > 0)
    return pd.DataFrame(offsets * factor, index=fit.offsets.index, columns=data.columns), factor


def _shrink(data, batch, protected=None, new=None):
    """Remove shrunken batch offsets, then align spread where batches clearly differ in it.

    The residuals of batch b and feature f are divided by exp(v / 2), where v is
    the log variance ratio to the pooled variance. v is shrunk towards the batch
    average by the method of moments, and a batch average or a spread between
    features within three standard errors of zero is treated as zero.
    new: optional (data, batch, protected) to correct with values estimated on `data`.
    """
    offsets, _ = shrunken_offsets(data, batch, protected)
    target, target_batch, target_cov = new or (data, batch, protected)
    n, levels = len(data), offsets.index

    def design(cov):
        return np.ones((len(cov), 1)) if protected is None else np.column_stack((np.ones(len(cov)), cov))
    if protected is None:
        base, base_new = design(data), design(target)
    else:
        both = pd.get_dummies(pd.concat([protected, target_cov], ignore_index=True), drop_first=True, dtype=float)
        base, base_new = design(both.to_numpy()[:n]), design(both.to_numpy()[n:])
    codes, codes_new = (levels.get_indexer(_labels(v, d.index)) for v, d in ((batch, data), (target_batch, target)))
    x, x_new = (np.column_stack((b, (c[:, None] == np.arange(1, len(levels))).astype(float)))
                for b, c in ((base, codes), (base_new, codes_new)))
    y, y_new = _matrix(data), _matrix(target)
    q, r = np.linalg.qr(x)
    coef = np.linalg.solve(r, q.T @ y)
    resid, resid_new = y - x @ coef, y_new - x_new @ coef
    leverage = (q ** 2).sum(1)
    noise = (resid ** 2).sum(0) / (n - x.shape[1])
    ok = noise > np.finfo(float).eps * np.maximum(1, y.var(0))
    out = y_new - offsets.to_numpy()[codes_new]
    features = ok.sum()
    for k in range(len(levels)):
        i, j = codes == k, codes_new == k
        df = (1 - leverage[i]).sum()
        if df < 3 or features < 2:
            continue
        v = np.log(np.maximum((resid[i][:, ok] ** 2).sum(0) / df / noise[ok], 1e-6)) - (digamma(df / 2) - np.log(df / 2))
        error, mean, spread = polygamma(1, df / 2), v.mean(), v.var()
        tau2 = max(0, spread - error)
        if abs(mean) <= 3 * np.sqrt(spread / features):
            mean = 0
        if tau2 <= 3 * (tau2 + error) * np.sqrt(2 / features):
            tau2 = 0
        v = mean + tau2 / (tau2 + error) * (v - v.mean())
        out[np.ix_(j, ok)] += resid_new[np.ix_(j, ok)] * np.expm1(-v / 2)
    return pd.DataFrame(out, index=target.index, columns=data.columns)


def worth_correcting(data, batch, protected=None):
    """Whether subtracting estimated batch offsets should reduce error.

    Subtraction trades the true shift for the error of its estimate. The mean
    squared true shift is estimated by offset^2 - error variance, so correcting
    pays off only when offset^2 exceeds twice the error variance on average.
    """
    fit = fit_batch(data, batch, protected)
    offsets = fit.offsets.to_numpy()
    codes = fit.offsets.index.get_indexer(_labels(batch, data.index))
    weights = np.bincount(codes) / len(codes)
    k = len(offsets)
    cov = np.zeros((k, k))
    cov[1:, 1:] = fit._batch_cov
    centre = np.eye(k) - np.outer(np.ones(k), weights)
    error = np.diag(centre @ cov @ centre.T) * fit._noise.mean()
    return bool(weights @ (offsets ** 2).mean(1) > 2 * (weights @ error))


CORRECT_METHODS = {
    "none": "No correction",
    "limma": "Linear-model batch offsets with protected covariates (limma removeBatchEffect)",
    "combat": "Empirical Bayes location and scale (ComBat)",
    "neuroharmonize": "ComBat with smooth effects of numeric covariates such as age (neuroHarmonize)",
    "cytonorm": "Cytometry: align marker quantiles within cell clusters, using shared reference samples (CytoNorm)",
    "ratio": "Offsets from a shared reference material in every batch",
    "center_mean": "Per-batch mean centring",
    "center_median": "Per-batch median centring",
    "zscore": "Per-batch mean and variance alignment",
    "quantile": "Quantile normalisation across samples",
    "qc_drift": "QC-based local-linear run-order drift correction",
    "qc_spline": "QC-based smoothing-spline run-order correction",
    "qc_rfsc": "QC random forest on run position (QC-RFSC, statTarget)",
    "serrf": "QC-based random-forest correction after SERRF",
    "waveica": "Remove batch-related independent components at each wavelet scale (WaveICA)",
    "eigenms": "Remove residual eigen-trends (EigenMS)",
    "sva": "Remove estimated hidden factors (surrogate variable analysis)",
    "ruvg": "Remove factors estimated from control features",
    "shrink": "Experimental: batch shifts and spread, shrunk towards no change",
}
_IGNORES_BIOLOGY = {"center_mean", "center_median", "zscore"}
_IN_SAMPLE = "The curves were fitted to the QC samples, so QC precision looks better than it is."


def _choose(x, design, obs, b, reference):
    has_ref = False
    if reference and reference in obs:
        flags = obs[reference].astype(bool)
        has_ref = pd.crosstab(b, flags).get(True, pd.Series(0, index=b.unique())).min() >= 2
    if design.status == "confounded":
        if has_ref:
            return "ratio", "Batch and biology are confounded, but every batch has shared reference samples."
        raise ValueError("Batch and the protected covariates are fully confounded and there are no shared "
                         "reference samples in every batch. No method can separate them. Add bridging "
                         "samples, or analyse each batch separately and combine the results.")
    varied = np.logical_and.reduce([np.ptp(x[(b == level).to_numpy()], axis=0) > 0 for level in b.unique()])
    if design.batch_sizes.min() < 2 or varied.sum() < 2:
        return "limma", ("Batch can be separated from the protected covariates. ComBat, the usual choice, needs two "
                         "samples in every batch and two features that vary within every batch.")
    return "combat", ("Batch can be separated from the protected covariates, and ComBat had the lowest error of the "
                      "established methods in the deepbatch benchmark.")


def correct(data, obs, *, method="auto", batch="batch", protected=(), reference="reference", order="order",
            controls=None, k=2, jobs=1):
    """Correct a samples-by-features analysis-scale DataFrame.

    method: a key of CORRECT_METHODS, or 'auto'. Auto picks ComBat when batch
    can be separated from the protected covariates ('limma' if a batch has a
    single sample), the shared-reference ratio when only references can separate
    batch from biology, and stops when neither is possible. It warns when the
    batch shifts look too small to be worth removing.
    jobs: parallel workers for 'serrf', the only slow method.
    Corrected values are for exploration, clustering and prediction. For
    differential testing, model batch directly on the original data.
    """
    if isinstance(protected, str):
        protected = [protected]
    protected = list(protected)
    missing = {batch, *protected} - set(obs)
    if missing:
        raise ValueError(f"Columns not found in obs: {', '.join(sorted(missing))}.")
    if method != "auto" and method not in CORRECT_METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from: auto, {', '.join(CORRECT_METHODS)}.")
    x = _matrix(data)
    b = _labels(obs[batch], data.index)
    obs = obs.loc[data.index]
    cov = obs[protected] if protected else None
    design = check_design(b, cov)
    codes, _ = _codes(b, data.index)
    notes = list(design.messages)
    reason = "Chosen by the user."
    if method == "auto":
        method, reason = _choose(x, design, obs, b, reference)
        if method != "ratio" and not worth_correcting(data, b, cov):
            notes.append("The estimated batch shifts are no larger than their own error, so correcting may add more "
                         "noise than it removes. Compare the result with method='none'. If samples differ in known "
                         "ways, such as material or tissue, protect those columns too: undeclared differences count "
                         "as noise and can hide a batch effect.")
        if reference in obs and order in obs and pd.api.types.is_numeric_dtype(obs[order]):
            qc = obs[order].where(obs[reference].astype(bool)).groupby(b).nunique()
            if qc.min() >= 4:
                notes.append("Shared QC samples and run order are available, so 'qc_drift' may also remove drift within batches; compare the two.")
    if method in _IGNORES_BIOLOGY and design.status != "balanced":
        notes.append(f"'{method}' ignores the protected covariates and will remove real biology in this design.")
    if design.status == "confounded" and method in _IGNORES_BIOLOGY:
        raise ValueError(f"'{method}' would remove the biology here: batch and protected covariates are confounded.")
    if method == "none":
        y = x.copy()
    elif method == "limma":
        y = fit_batch(data, b, cov).correct(data, b).to_numpy()
    elif method == "shrink":
        y = _shrink(data, b, cov).to_numpy()
    elif method in ("combat", "ratio", "qc_drift"):
        meta = obs[protected].copy()
        meta["batch"] = b
        if method != "combat":
            if reference not in obs:
                raise ValueError(f"'{method}' needs a Boolean '{reference}' column marking shared reference samples.")
            meta["reference"] = obs[reference]
        if method == "qc_drift":
            if order not in obs:
                raise ValueError(f"'qc_drift' needs a numeric run-order column named '{order}'.")
            meta["order"] = obs[order]
        if method == "qc_drift":
            notes.append(_IN_SAMPLE)
        elif method == "ratio":
            notes.append("The offsets come from the reference samples, so their agreement looks better than it is.")
        name = "reference" if method == "ratio" else method
        y = fit_correction(data, meta, name, protected=protected if method == "combat" else ()).transform(
            data, meta).to_numpy()
    elif method == "neuroharmonize":
        y = _neuroharmonize(x, b, cov)
    elif method == "cytonorm":
        if reference not in obs:
            raise ValueError(f"'cytonorm' needs a Boolean '{reference}' column marking cells of the shared reference.")
        y, found = _cytonorm(x, b, obs[reference].astype(bool).to_numpy())
        notes.append(f"Markers were aligned within {found} cell clusters.")
    elif method == "serrf":
        if {reference, order} - set(obs):
            raise ValueError(f"'serrf' needs the columns '{reference}' and '{order}'.")
        y = _serrf(x, codes, obs[reference].astype(bool).to_numpy(), obs[order].to_numpy(float), jobs=jobs)
        notes.append("QC samples were corrected out of sample, so their precision is not overstated.")
    elif method == "qc_spline":
        if {reference, order} - set(obs):
            raise ValueError(f"'qc_spline' needs the columns '{reference}' and '{order}'.")
        y = _qc_spline(x, codes, obs[reference].astype(bool).to_numpy(), obs[order].to_numpy(float))
        notes.append(_IN_SAMPLE)
    elif method == "qc_rfsc":
        if {reference, order} - set(obs):
            raise ValueError(f"'qc_rfsc' needs the columns '{reference}' and '{order}'.")
        _whole_run(obs[order], method)
        y = _qc_rfsc(x, obs[reference].astype(bool).to_numpy(), obs[order].to_numpy(float))
        notes.append("QC-RFSC learns one curve over the whole run and does not use the batch labels.")
    elif method == "waveica":
        if order not in obs:
            raise ValueError(f"'waveica' needs a numeric run-order column named '{order}'.")
        _whole_run(obs[order], method)
        y = _waveica(x, codes, obs[order].to_numpy(float), [pd.factorize(cov[c])[0] for c in protected])
        if not protected:
            notes.append("Without protected covariates, 'waveica' may remove biology that is unevenly spread over batches.")
    elif method == "eigenms":
        if cov is None:
            raise ValueError("'eigenms' needs protected covariates, so that biology is not mistaken for a trend.")
        y, found = _eigenms(x, np.column_stack((np.ones(len(x)), _encode(cov))))
        notes.append(f"Removed {found} trend{'s' * (found != 1)}. Tests between groups on these values will look too "
                     "significant, because the trends were estimated from the same data." if found else
                     "No significant trends were found, so the data are unchanged.")
    elif method == "sva":
        if cov is None:
            raise ValueError("'sva' needs protected covariates, so that biology is not mistaken for a hidden factor.")
        y, found = _sva(x, np.column_stack((np.ones(len(x)), _encode(cov))))
        notes.append(f"Removed {found} estimated hidden factor{'s' * (found != 1)}." if found else
                     "No hidden factors were found, so the data are unchanged.")
    elif method == "center_mean":
        y = _center(x, codes, "mean")
    elif method == "center_median":
        y = _center(x, codes, "median")
    elif method == "zscore":
        y = _zscore(x, codes)
    elif method == "quantile":
        y = _quantile(x)
        notes.append("Quantile normalisation aligns whole samples and may leave feature-level batch effects.")
    elif method == "ruvg":
        if controls is None or not len(controls):
            raise ValueError("'ruvg' needs `controls`: features that should not differ between biological groups.")
        idx = data.columns.get_indexer(controls)
        if (idx < 0).any():
            raise ValueError("Some control features are not in the data.")
        y = _ruvg(x, idx, k)
    return CorrectionResult(pd.DataFrame(y, index=data.index, columns=data.columns), data, obs, method, reason,
                            design, notes, dict(batch=batch, protected=protected, reference=reference, order=order))
