"""Planning before the first measurement: batches, run order, what a design can show, and power."""
import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import nct, t as t_dist

from .design import _encode
from .model import _marked, _own_sets


def _qcs(samples, every):
    """QC samples needed when one opens the batch and one follows every so many samples, and the last sample."""
    return 1 + math.ceil(samples / every) if every else 0


def _indicators(table, balance):
    """One column per level of every variable and per combination, and one that counts the samples."""
    parts = []
    for name in balance:
        col = table[name]
        if col.isna().any():
            raise ValueError(f"The column '{name}' has missing values.")
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col) and col.nunique() > 6:
            col = pd.Series(np.ceil(4 * col.rank(method="average") / len(col)), col.index)  # Quarters
        parts.append(pd.factorize(col)[0])
    if len(parts) > 1:
        parts += [pd.factorize(pd.Series(list(zip(*c))))[0] for c in itertools.combinations(parts, 2)]
    if len(balance) > 2:
        parts.append(pd.factorize(pd.Series(list(zip(*parts[:len(balance)]))))[0])
    return np.hstack([np.ones((len(table), 1)), *((p[:, None] == np.arange(p.max() + 1)).astype(float) for p in parts)])


def _spread(units, batches, room, rng, swaps):
    """Batch of every unit (samples that stay together), as even as possible. None if they do not fit."""
    weight = batches / units.sum(axis=0)
    count, batch = np.zeros((batches, units.shape[1])), np.full(len(units), -1)
    for u in sorted(rng.permutation(len(units)), key=lambda u: -units[u, 0]):
        cost = ((2 * count * units[u] + units[u] ** 2) * weight).sum(axis=1).round(9)
        cost[count[:, 0] + units[u, 0] > room] = np.inf
        if np.isinf(cost).all():
            return None
        batch[u] = rng.choice(np.flatnonzero(cost == cost.min()))
        count[batch[u]] += units[u]
    for u, v in rng.integers(len(units), size=(swaps, 2)):
        a, b, gain = batch[u], batch[v], units[v] - units[u]
        if a != b and count[a, 0] + gain[0] <= room and count[b, 0] - gain[0] <= room and \
                (weight * gain * (count[a] - count[b] + gain)).sum() < 1e-9:
            count[a] += gain
            count[b] -= gain
            batch[u], batch[v] = b, a
    return batch


def plan_batches(samples, *, size=None, batches=None, balance=(), subject=None, qc_every=0, seed=0):
    """Divide samples into batches and put them in a random run order.

    samples: table with one row per sample.
    size: positions in one batch, including QC samples. Or give the number of batches instead.
    balance: columns to spread evenly over the batches, such as group and sex. Numeric columns are split into quarters.
    subject: column of the person or animal. All samples of one subject stay in the same batch.
    qc_every: put a pooled QC sample at the start of each batch and after every so many samples.

    Returns the table in run order, with batch, position in the batch, order over all batches, and reference, which
    marks the QC samples. These are the names that the other functions look for.
    """
    balance = [balance] if isinstance(balance, str) else list(balance)
    lost = {*balance, *([subject] if subject else [])} - set(samples)
    if lost:
        raise ValueError(f"Columns not found in the table: {', '.join(sorted(lost))}.")
    if (size is None) == (batches is None):
        raise ValueError("Give either size or batches.")
    n, k = len(samples), batches
    if n < 2 or not samples.index.is_unique:
        raise ValueError("Supply at least two samples with unique names.")
    if qc_every < 0 or (k is not None and not 1 <= k <= n):
        raise ValueError("Give between one batch and one per sample, and a qc_every of zero or more.")
    most = n
    if size is not None:
        most = max((m for m in range(1, n + 1) if m + _qcs(m, qc_every) <= size), default=0)
        if not most:
            raise ValueError("A batch of this size has no room for a sample next to its QC samples.")
        k = math.ceil(n / most)
    rng = np.random.default_rng(seed)
    unit = np.arange(n) if subject is None else _own_sets(samples[subject])
    marks = _indicators(samples, balance)
    units = np.array([marks[unit == u].sum(axis=0) for u in range(unit.max() + 1)])
    if units[:, 0].max() > most:
        raise ValueError("One subject has more samples than fit in a batch.")
    if batches is not None and k > len(units):
        raise ValueError("There are fewer subjects than batches.")
    while True:
        found = (_spread(units, k, room, rng, 40 * len(units)) for room in range(math.ceil(n / k), most + 1))
        batch = next((b for b in found if b is not None), None)
        if batch is not None:
            break
        k += 1
    batch, rows = rng.permutation(k)[batch][unit], []
    for b in range(k):
        mine = rng.permutation(np.flatnonzero(batch == b))
        for i, s in enumerate(mine):
            if qc_every and i % qc_every == 0:
                rows.append((-1, b))
            rows.append((s, b))
        if qc_every:
            rows.append((-1, b))
    index, b = np.array(rows).T
    qc = index < 0
    names = samples.index[np.where(qc, 0, index)].astype(object).to_numpy().copy()
    names[qc] = [f"QC{i + 1}" for i in range(qc.sum())]
    if len(set(names)) < len(names):
        raise ValueError("Sample names such as 'QC1' are needed for the QC samples. Rename yours.")
    drop = [c for c in ("batch", "position", "order", "reference") if c in samples]
    if drop:
        raise ValueError(f"Rename these columns first, because the plan adds them: {', '.join(drop)}.")
    plan = samples.reindex(pd.Index(names, name=samples.index.name))
    return plan.assign(batch=[f"batch{i + 1}" for i in b], position=pd.Series(b).groupby(b).cumcount().to_numpy() + 1,
                       order=np.arange(1, len(b) + 1), reference=qc)


def _scaled(x):
    """Columns with mean 0 and spread 1, so that large numbers do not hide small ones, and the spreads."""
    spread = x.std(axis=0)
    spread = np.where(spread > 0, spread, 1)
    return (x - x.mean(axis=0)) / spread, spread


def _contrasts(obs, batch, group, protected):
    """Variance factor of each group comparison without and with batch in the model, and the residual df."""
    protected = [protected] if isinstance(protected, str) else list(protected)
    lost = {batch, group, *protected} - set(obs)
    if lost:
        raise ValueError(f"Columns not found in obs: {', '.join(sorted(lost))}.")
    shared = _marked(obs)
    if shared is not None:
        obs = obs[~shared]
    if obs[[batch, group, *protected]].isna().any().any():
        raise ValueError("Batch and group columns have missing values.")
    g, n, unit = obs[group], len(obs), 1.0
    if pd.api.types.is_numeric_dtype(g) and not pd.api.types.is_bool_dtype(g):
        marks, unit = _scaled(g.to_numpy(float)[:, None])
        unit, pairs = unit[0], [(f"{group}, per unit", np.array([1.0]))]
    else:
        levels = list(pd.unique(g))
        if len(levels) < 2:
            raise ValueError("Supply at least two groups.")
        marks = np.column_stack([(g == v).to_numpy(float) for v in levels])
        pairs = [(f"{levels[j]} - {levels[i]}", np.eye(len(levels))[j] - np.eye(len(levels))[i])
                 for i, j in itertools.combinations(range(len(levels)), 2)]
    other = np.column_stack([np.ones(n), *([_scaled(_encode(obs[protected]))[0]] if protected else [])])
    out = []
    for base in (other, np.column_stack((other, pd.get_dummies(obs[batch].astype(str), dtype=float)))):
        x = np.column_stack((marks, base))
        inverse, rank = np.linalg.pinv(x.T @ x, hermitian=True, rcond=1e-10), np.linalg.matrix_rank(x)
        rows = [np.append(c, np.zeros(base.shape[1])) for _, c in pairs]
        seen = [np.allclose(c @ inverse @ (x.T @ x), c, atol=1e-6) for c in rows]
        out.append([c @ inverse @ c / unit ** 2 if s else np.inf for c, s in zip(rows, seen)])
        df = n - rank
    return [name for name, _ in pairs], np.array(out[0]), np.array(out[1]), df, n


def design_efficiency(obs, *, batch="batch", group="group", protected=()):
    """How much of the information about group differences is left once batch is in the model.

    An efficiency of 1 means that batch costs nothing, 0.5 that the study is as precise as one with half the samples
    and no batches, and 0 that the groups cannot be compared at all. QC samples, marked in reference, are left out.
    """
    names, alone, joint, _, n = _contrasts(obs, batch, group, protected)
    if np.isinf(alone).any():
        raise ValueError("The group and the protected covariates are fully confounded.")
    e = np.where(np.isinf(joint), 0, alone / joint).clip(0, 1)

    def words(v):
        if v == 0:
            return "Cannot be compared: no batch, or chain of batches, holds both."
        text = "Batch costs almost nothing" if v >= 0.95 else "Batch costs some precision" if v >= 0.7 else \
            "Batch costs much precision"
        return f"{text}: {n} samples count like {int(v * n + 0.5)}."

    return pd.DataFrame({"efficiency": e, "samples_worth": e * n, "meaning": [words(v) for v in e]},
                        pd.Index(names, name="comparison"))


def group_power(obs, effect, sd, *, batch="batch", group="group", protected=(), alpha=0.05):
    """Chance to find a group difference with this design, for a two-sided t-test with batch in the model.

    effect: true difference, on the scale of the data (1 is a doubling on log2 values). May be a list.
    sd: standard deviation between samples of one group and batch, on the same scale.
    alpha: limit for the p-value of one feature. Use a small one when many features are tested, such as 0.001.
    """
    names, _, factor, df, _ = _contrasts(obs, batch, group, protected)
    effect = np.atleast_1d(np.asarray(effect, float))
    if not sd > 0 or not 0 < alpha < 1 or not np.isfinite(effect).all():
        raise ValueError("Use a positive sd, an alpha between 0 and 1, and finite effects.")
    if df < 1:
        raise ValueError("There are too few samples for this many groups and batches.")
    cut, rows = t_dist.isf(alpha / 2, df), []
    for name, v in zip(names, factor):
        for e in effect:
            shift = abs(e) / (sd * np.sqrt(v))
            # The far tail is not a number for large shifts, where it is practically zero.
            power = 0.0 if np.isinf(v) else alpha if shift == 0 else min(
                1.0, np.nan_to_num(nct.sf(cut, df, shift), nan=1.0) + np.nan_to_num(nct.cdf(-cut, df, shift)))
            rows.append((name, e, power))
    return pd.DataFrame(rows, columns=["comparison", "effect", "power"])
