"""Corrections for microbiome studies: ConQuR for raw counts, percentiles for case-control data."""
import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.special import expit

from ._table import CORRECT_METHODS, COUNT_METHODS
from .model import _labels


def _blocks(s, reference):
    """Model columns of each covariate, the batch last: one 0/1 column per level, or one scaled numeric column."""
    out = []
    for name in s.protected:
        v = s.cov[name]
        if v.nunique() < 2:
            continue
        if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
            out.append(((v - v.mean()) / v.std()).to_numpy(float)[:, None])
        else:
            out.append(pd.get_dummies(v.astype(str), dtype=float).to_numpy())
    levels = np.append(reference, np.setdiff1d(s.codes, reference))
    return out + [(s.codes[:, None] == levels).astype(float)]


def _design(blocks, rows=slice(None)):
    """Intercept and contrasts between the levels seen in `rows`, for all samples, and the number of batch columns."""
    parts = [b if b.shape[1] == 1 else b[:, b[rows].any(axis=0)][:, 1:] for b in blocks]
    return np.hstack([np.ones((len(blocks[0]), 1)), *parts]), parts[-1].shape[1]


def _logistic(x, y):
    """Coefficients of a logistic regression, by the same steps as R's glm.

    The steps matter where presence follows perfectly from the covariates: the best
    coefficients are then infinite, and the result is where the steps end.
    """
    eta, last, eps = np.where(y, 1, -1) * np.log(3), np.inf, np.finfo(float).eps
    for step in range(26):
        far = np.abs(eta) > 30
        odds = np.where(far, eps ** -np.sign(eta), np.exp(np.clip(eta, -30, 30)))
        p = odds / (1 + odds)
        loss = -2 * np.log(np.where(y, p, 1 - p)).sum()
        if step == 25 or abs(loss - last) < 1e-8 * (loss + 0.1):
            return coef
        last = loss
        slope = np.where(far, eps, p / (1 + odds))
        w = slope / np.sqrt(p * (1 - p))
        q, r = np.linalg.qr(x * w[:, None])
        coef = np.linalg.solve(r, q.T @ (w * (eta + (y - p) / slope)))
        eta = x @ coef


def _quantile_fits(x, y, taus):
    """Coefficients (one column per level) of linear quantile regression, exact, by the simplex method.

    A solution passes through as many points as there are coefficients. One point is
    swapped at a time until no swap lowers the loss, starting from the level before.
    """
    basis = qr(x.T, mode="r", pivoting=True)[1][:x.shape[1]]
    out = np.empty((x.shape[1], len(taus)))
    for k, tau in enumerate(taus):
        for _ in range(100 * len(x)):
            inverse = np.linalg.inv(x[basis])
            coef = inverse @ y[basis]
            resid = y - x @ coef
            resid[basis] = 0
            weight = tau - (resid < 0)
            weight[basis] = 0
            pull = -(weight @ x) @ inverse
            excess = np.maximum(pull - tau, tau - 1 - pull)
            j = excess.argmax()
            if excess[j] < 1e-10:
                break
            step = x @ inverse[:, j] * (-1 if pull[j] > tau else 1)
            step[basis] = 0
            ahead = np.flatnonzero(np.where(resid < 0, -step, step) > 1e-9)
            ahead = ahead[np.argsort(resid[ahead] / step[ahead])]
            # Move past points until the loss would rise again. The point reached there joins the solution.
            reach = np.searchsorted(np.cumsum(np.abs(step[ahead])), excess[j])
            basis[j] = ahead[min(reach, len(ahead) - 1)]
        else:
            raise ValueError("Quantile regression did not converge.")
        out[:, k] = coef
    return out


def _curve(score, nonzero):
    """Quantiles of the count at each level (samples in rows): zeros first, then those of the nonzero counts.

    score: log odds that the taxon is present in each sample.
    """
    k = nonzero.shape[1] + 1
    place = 1 - (1 - np.arange(1, k) / k) / expit(np.clip(score, -30, 30))[:, None]
    # The nearest fitted level. The small margin settles ties in the same way everywhere.
    nearest = np.clip(np.ceil(place * k - 0.5 - 1e-6), 1, k - 1).astype(int) - 1
    return np.where(place > 1e-9, np.take_along_axis(nonzero, nearest, axis=1), 0)


def _move(y, own, target):
    """Move each count to the target quantile at the levels where its own quantiles equal it.

    Several such levels are averaged. Without any, the highest level below the count is used.
    """
    same, below = own == y[:, None], own < y[:, None]
    hits = same.sum(axis=1)
    last = np.where(below.any(axis=1), below.shape[1] - 1 - below[:, ::-1].argmax(axis=1), 0)
    mean = (same * target).sum(axis=1) / np.maximum(hits, 1)
    return np.maximum(np.round(np.where(hits > 0, mean, target[np.arange(len(y)), last])), 0)


def _conqur(y, blocks, taus, u=None):
    """ConQuR for one taxon; None if its nonzero counts cannot support the model.

    Written from Ling et al. (2022), doi:10.1038/s41467-022-33071-9. A logistic model
    gives the chance that the taxon is present, and quantile regression the spread of
    its nonzero counts. Each count keeps its place in this distribution while the
    batch changes to the reference batch.
    """
    on = y > 0
    x, own = _design(blocks, on)
    # Every level of a term counts, also those without a nonzero count.
    needed = 1 + sum(max(b.shape[1] - 1, 1) for b in blocks if b.shape[1] == 1 or b[on].any(axis=0).sum() > 1)
    if on.sum() <= needed or np.linalg.matrix_rank(x[on]) < x.shape[1]:
        return None
    if u is None:
        # Numbers between 0 and 1 that look random but are the same in every run.
        i = np.arange(1, on.sum() + 1)
        u = (np.sqrt(2) * i + np.sqrt(3) * i ** 2) % 1
    # They break ties between counts. As tiny differences in weight, they also leave a single best solution.
    w = 1 + 1e-5 * u
    spread = _quantile_fits(x[on] * w[:, None], (y[on] + u) * w, taus)
    full, batch = _design(blocks)
    score = _logistic(full, on)
    # Without the batch columns, which come last, every sample is in the reference batch.
    a, b = full.shape[1] - batch, x.shape[1] - own
    return _move(y, _curve(full @ score, np.ceil(x @ spread - 1)),
                 _curve(full[:, :a] @ score[:a], np.ceil(x[:, :b] @ spread[:b] - 1)))


def _match_quantiles(y, codes, reference, quantiles):
    """ConQuR without covariates: move the observed quantiles of each batch to those of the reference batch."""
    level = np.arange(1, quantiles + 1)
    curves = np.stack([np.sort(y[codes == i])[-(-(codes == i).sum() * level // (quantiles + 1)) - 1]
                       for i in range(codes.max() + 1)])
    return _move(y, curves[codes], np.broadcast_to(curves[reference], (len(y), quantiles)))


@COUNT_METHODS.add("conqur", "Conditional quantile regression for microbiome counts (ConQuR)")
def _run_conqur(s, reference_batch=None, quantiles=199):
    sizes, labels = np.bincount(s.codes), s.batch.astype(str).drop_duplicates().tolist()
    if sizes.min() < 2:
        raise ValueError("'conqur' needs at least two samples per batch.")
    if quantiles != int(quantiles) or quantiles < 1:
        raise ValueError("quantiles must be a whole number of at least 1.")
    if reference_batch is None:
        reference = sizes.argmax()
        s.notes.append(f"Batch '{labels[reference]}' is the reference because it has the most samples. The other "
                       "batches are moved to its level, so set reference_batch to the batch you trust most.")
    elif str(reference_batch) in labels:
        reference = labels.index(str(reference_batch))
    else:
        raise ValueError(f"There is no batch '{reference_batch}'. Choose reference_batch from: {', '.join(labels)}.")
    blocks = _blocks(s, reference)
    full = _design(blocks)[0]
    if np.linalg.matrix_rank(full) < full.shape[1]:
        raise ValueError("Some protected covariates carry the same information. Drop one of them.")
    levels = np.arange(1, quantiles + 1) / (quantiles + 1)
    out, seen, left = s.x.copy(), s.x.any(axis=0), 0
    for j in np.flatnonzero(seen):
        new = (_conqur(s.x[:, j], blocks, levels) if len(blocks) > 1 else
               _match_quantiles(s.x[:, j], s.codes, reference, quantiles))
        if new is None:
            left += 1
        else:
            out[:, j] = new
    if left == seen.sum():
        raise ValueError("No taxon has enough nonzero counts for this many batches and protected covariates.")
    if left:
        s.notes.append(f"{left} of {len(seen)} taxa were left as they were, because they have too few nonzero counts "
                       "to separate batch from the protected covariates.")
    gone = (seen & ~out.any(axis=0)).sum()
    if gone:
        s.notes.append(f"{gone} of {len(seen)} taxa do not occur in the reference batch and are now zero in every "
                       "sample.")
    return out


@CORRECT_METHODS.add("percentile", "Percentiles of the controls in each batch, for case-control studies")
def _percentile(s, group=None, control="control", spread_zeros=True, seed=0):
    """Written from Gibbons et al. (2018), doi:10.1371/journal.pcbi.1006102."""
    if group is None:
        if len(s.protected) != 1:
            raise ValueError("'percentile' needs group: the name of the column that says which samples are controls.")
        group = s.protected[0]
    if group not in s.obs:
        raise ValueError(f"Column not found in obs: {group}.")
    label = _labels(s.obs[group], s.data.index).astype(str)
    known = (label == str(control)).to_numpy()
    if not known.any():
        raise ValueError(f"Column '{group}' has no level '{control}'. Set control to the level that marks the "
                         f"controls: {', '.join(label.unique())}.")
    size = pd.Series(known).groupby(s.batch.astype(str).to_numpy(), sort=False).sum()
    if size.min() == 0:
        raise ValueError(f"'percentile' needs controls in every batch. There are none in: "
                         f"{', '.join(size.index[size == 0])}.")
    s.notes.append("The result holds percentiles among the controls of each batch (0 to 100), not abundances.")
    if size.min() < 30:
        s.notes.append(f"Batch '{size.idxmin()}' has only {size.min()} controls. The authors of the method strongly "
                       "advise against fewer than 30, and their own tool refuses fewer than 10.")
    x = s.x.copy()
    zero = x == 0
    if (x >= 0).all() and (x == np.floor(x)).all():
        s.notes.append("The values look like raw counts. Supply proportions instead, or samples with more reads get "
                       "higher percentiles.")
    others = [p for p in s.protected if p != group]
    if others:
        s.notes.append(f"'percentile' ignores the protected covariates {', '.join(others)}. Differences in them "
                       "between the controls of the batches are removed as well.")
    if spread_zeros and (x >= 0).all() and not zero.all():
        # Random values below every other one. Tied zeros would sit at a different percentile in each batch.
        x[zero] = np.random.default_rng(seed).random(zero.sum()) * x[~zero].min()
    out = np.empty_like(x)
    for i in range(len(size)):
        at = s.codes == i
        for j, base in enumerate(np.sort(x[at & known], axis=0).T):
            v = x[at, j]
            out[at, j] = 50 * (np.searchsorted(base, v) + np.searchsorted(base, v, side="right")) / len(base)
    return out
