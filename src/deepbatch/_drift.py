"""Drift within batches, found from the run order alone, without QC samples."""
import numpy as np
import pandas as pd

from ._shrinkage import _moderate, _posterior, _shrink
from ._table import CORRECT_METHODS
from .model import _dummies


def _waves(codes, order, most, per_wave):
    """Slow cosine waves along the run of every batch, one for each `per_wave` samples and at most `most` in a batch."""
    waves = [np.empty((len(codes), 0))]
    for i in np.unique(codes):
        rows = np.flatnonzero(codes == i)
        place = (order[rows].argsort().argsort() + 0.5) / len(rows)
        part = np.zeros((len(codes), min(most, len(rows) // per_wave)))
        part[rows] = np.sqrt(2) * np.cos(np.pi * np.outer(place, np.arange(1, part.shape[1] + 1)))
        waves.append(part)
    return np.hstack(waves)


def _left(cov, batches, waves):
    """Smallest share of the variation of a covariate within batches that the waves do not explain."""
    parts = [np.linalg.qr(known)[0] for known in (batches, np.hstack((batches, waves)))]
    inside, beyond = (((cov - q @ (q.T @ cov)) ** 2).sum(axis=0) for q in parts)
    varies = inside > 1e-9 * np.maximum(1, (cov ** 2).sum(axis=0))
    return float((beyond[varies] / inside[varies]).min(initial=1))


def _drift(y, codes, cov, order, *, waves=3, per_wave=5, alpha=0.01, permutations=200, seed=0):
    """Estimate drift that many features share. Returns the drift of every value and a note on what was found.

    What is left after batches and covariates is projected on slow waves along the run. A pattern across features counts
    as drift only if it is stronger there than after shuffling the samples within their batches, which keeps all links
    between features. So a hidden factor that has nothing to do with the run order stays in the data. How much each
    feature follows a pattern is then shrunk towards zero, with the shuffled runs as the measure of chance.
    """
    none, n = np.zeros_like(y), len(y)
    z = _waves(codes, order, waves, per_wave)
    batches = (codes[:, None] == np.arange(codes.max() + 1)).astype(float)
    known = np.linalg.qr(np.column_stack((batches, cov)))[0]
    free = z - known @ (known.T @ z)
    df = n - known.shape[1]
    if not z.shape[1] or df - z.shape[1] < 3:
        return none, "The batches are too small to look for drift within them."
    left = _left(cov, batches, z)
    if left < 0.25:
        return none, "The run order follows the protected covariates, so drift was not removed: it could be biology."
    q, r = np.linalg.qr(free)
    if np.abs(np.diag(r)).min() < 1e-6 * np.sqrt(n):
        return none, "In a batch the run order cannot be told from the protected covariates, so no drift was removed."
    resid = y - known @ (known.T @ y)
    noise = (resid ** 2).sum(axis=0) / df
    ok = noise > np.finfo(float).eps * np.maximum(1, y.var(axis=0))
    if ok.sum() < 2:
        return none, "Too few features vary to look for drift."
    sd = np.sqrt(_moderate(noise[ok], df)[0])
    resid = resid[:, ok] / sd
    gram = resid @ resid.T
    strength, patterns = np.linalg.eigh(q.T @ gram @ q)
    strength, patterns = strength[::-1], patterns[:, ::-1]
    rng, rows = np.random.default_rng(seed), [np.flatnonzero(codes == i) for i in np.unique(codes)]
    chance = np.empty((permutations, len(strength)))
    for k in range(permutations):
        mixed = q.copy()
        for i in rows:
            mixed[i] = q[rng.permutation(i)]
        mixed -= known @ (known.T @ mixed)
        chance[k] = np.linalg.eigvalsh(mixed.T @ gram @ mixed)[::-1]
    p = (1 + (chance >= strength).sum(axis=0)) / (permutations + 1)
    keep = len(p) if (p <= alpha).all() else int(np.argmax(p > alpha))
    if not keep:
        return none, "No drift along the run order was found beyond chance, so none was removed."
    follows = patterns[:, :keep].T @ (q.T @ resid)
    error = chance[:, :keep].mean(axis=0) / ok.sum()
    follows = np.vstack([_posterior(f[None], e[None]) for f, e in zip(follows, error)])
    out = none
    out[:, ok] = z @ np.linalg.solve(r, patterns[:, :keep]) @ follows * sd
    for i in rows:
        out[i] -= out[i].mean(axis=0)
    share = strength[:keep].sum() / np.trace(gram)
    note = (f"Drift along the run order was removed: {keep} shared pattern{'s' * (keep > 1)}, {100 * share:.0f}% of "
            "the variation within batches.")
    if left < 0.5:
        note += (" The run order partly follows the protected covariates, so their effect now rests on the drift being "
                 "smooth. Compare the result with method='shrink'.")
    return out, note


@CORRECT_METHODS.add("drift", "Experimental: drift along the run order without QC samples, then 'shrink'")
def _run_drift(s, waves=3, permutations=200, seed=0):
    cov = np.empty((len(s.x), 0)) if s.cov is None else _dummies(s.cov).to_numpy(float)
    found, note = _drift(s.x, s.codes, cov, s.run_order("drift"), waves=waves, permutations=permutations, seed=seed)
    s.notes.append(note)
    data = pd.DataFrame(s.x - found, index=s.data.index, columns=s.data.columns)
    return _shrink(data, s.batch, s.cov).to_numpy()
