"""Corrections that follow the run order, most of them through repeated QC samples."""
import numpy as np
import pandas as pd

from ._general import _fitted
from ._table import CORRECT_METHODS

IN_SAMPLE = "The curves were fitted to the QC samples, so QC precision looks better than it is."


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


@CORRECT_METHODS.add("qc_drift", "QC-based local-linear run-order drift correction")
def _run_qc_drift(s):
    s.notes.append(IN_SAMPLE)
    return _fitted(s, "qc_drift", reference=s.references("qc_drift"), order=s.run_order("qc_drift"))


@CORRECT_METHODS.add("qc_spline", "QC-based smoothing-spline run-order correction")
def _run_qc_spline(s):
    s.notes.append(IN_SAMPLE)
    return _qc_spline(s.x, s.codes, s.references("qc_spline"), s.run_order("qc_spline"))


@CORRECT_METHODS.add("qc_rfsc", "QC random forest on run position (QC-RFSC, statTarget)")
def _run_qc_rfsc(s, trees=500, seed=0):
    s.notes.append("QC-RFSC learns one curve over the whole run and does not use the batch labels.")
    return _qc_rfsc(s.x, s.references("qc_rfsc"), s.run_order("qc_rfsc", whole=True), trees=trees, seed=seed)


@CORRECT_METHODS.add("serrf", "QC-based random-forest correction after SERRF")
def _run_serrf(s, neighbors=10, trees=200, seed=0, jobs=1):
    s.notes.append("QC samples were corrected out of sample, so their precision is not overstated.")
    return _serrf(s.x, s.codes, s.references("serrf"), s.run_order("serrf"), neighbors=neighbors, trees=trees,
                  seed=seed, jobs=jobs)


@CORRECT_METHODS.add("waveica", "Remove batch-related independent components at each wavelet scale (WaveICA)")
def _run_waveica(s, components=20, cutoff=0.05):
    if not s.protected:
        s.notes.append("Without protected covariates, 'waveica' may remove biology that is unevenly spread over batches.")
    return _waveica(s.x, s.codes, s.run_order("waveica", whole=True), [pd.factorize(s.cov[c])[0] for c in s.protected],
                    components=components, cutoff=cutoff)
