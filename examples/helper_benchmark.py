"""Benchmark of corrections that need control features, internal standards, replicates or raw counts.

Usage: python helper_benchmark.py OUT.csv [REPEATS] [WORKERS]

Rules, set before the first run: a pooled sample is measured six times in every batch, six internal standards were added in
equal amounts to every sample, and 40 of 200 features are known not to differ between the groups. Every method gets the
help it asks for. ComBat gets none and is the yardstick. Errors are taken over the 200 features and the study samples,
relative to no correction.
Two kinds of unwanted variation: 'batch' shifts whole batches, 'sample' also varies from sample to sample, as uneven
injection volumes do. Both act through three hidden factors, which suits the methods that estimate factors.
"""
import itertools
import multiprocessing as mp
import sys
import warnings
import zlib

import numpy as np
import pandas as pd

import deepbatch as db

STANDARDS, CONTROLS = [f"IS{i}" for i in range(6)], [f"f{i}" for i in range(160, 200)]
METHODS = {"none": {}, "combat": {}, "recombat": {}, "ratio": {}, "ruvg": {"controls": CONTROLS}, "ruv3": {"controls": CONTROLS},
           "standard_mean": {"standards": STANDARDS}, "nomis": {"standards": STANDARDS}, "ccmn": {"standards": STANDARDS},
           "bmis": {"standards": STANDARDS}}
COUNTS = {"none": {}, "combat": {}, "combat_seq": {}, "ruvseq": {"controls": CONTROLS}}


def make(kind, strength, batches, confounding, seed):
    """Log values with and without unwanted variation: 200 features and 6 standards, 24 samples in every batch."""
    rng = np.random.default_rng([seed, zlib.crc32(repr((kind, strength, batches, confounding)).encode())])
    b = np.repeat(np.arange(batches), 24)
    pool = np.tile(np.arange(24) < 6, batches)
    share = 0.5 + confounding * (b / (batches - 1) - 0.5)
    case = ~pool & (rng.random(len(b)) < share)
    effect = np.where(np.arange(200) < 60, rng.normal(0, 1, 200), 0)
    own = np.where(pool[:, None], 0, rng.normal(0, 0.4, (len(b), 200)))  # Differences between subjects.
    truth = np.hstack([own + np.outer(case, effect), np.zeros((len(b), 6))]) + rng.normal(8, 1, 206)
    factors = rng.normal(0, 1, (batches, 3))[b]
    if kind == "sample":
        factors = factors + rng.normal(0, 0.7, (len(b), 3))
    loadings = rng.normal(0, 1, (3, 206)) + np.array([[1.0], [0], [0]])  # The first factor moves all features alike.
    noise = rng.normal(0, 0.2, truth.shape)
    columns = [f"f{i}" for i in range(200)] + STANDARDS
    index = [f"s{i}" for i in range(len(b))]
    obs = pd.DataFrame({"batch": b.astype(str), "group": np.where(pool, "pool", np.where(case, "case", "control")),
                        "reference": pool}, index)
    clean = pd.DataFrame(truth + noise, index, columns)
    return clean + strength * factors @ loadings / 2, clean, obs


def errors(y, truth, obs):
    study, case = ~obs.reference, obs.group == "case"
    y, t = (d.loc[study].iloc[:, :200] for d in (y, truth))
    gap = lambda d: d[case[study]].mean() - d[~case[study]].mean()
    centred = (y - y.mean()) - (t - t.mean())
    return float(np.sqrt((centred ** 2).to_numpy().mean())), float(np.sqrt(((gap(y) - gap(t)) ** 2).mean()))


def run(job):
    warnings.simplefilter("ignore")
    scale, kind, strength, batches, confounding, seed = job
    x, truth, obs = make(kind, strength, batches, confounding, seed)
    rows, log = [], lambda c: np.log(1e4 * c.div(c.sum(axis=1), axis=0) + 1)
    if scale == "counts":
        rng = np.random.default_rng(seed)
        u = rng.random((len(x), 200))
        from scipy.stats import nbinom
        depth = rng.uniform(0.6, 1.4, len(x))[:, None]
        # Log values near 8 become counts near 50. The same random numbers serve both tables.
        draw = lambda d: pd.DataFrame(nbinom.ppf(u, 8, 8 / (8 + depth * np.exp(d.iloc[:, :200].clip(upper=14) - 4))).astype(int),
                                      d.index, d.columns[:200])
        x, truth = draw(x), log(draw(truth))
    for method, options in (COUNTS if scale == "counts" else METHODS).items():
        note = ""
        try:
            if method in ("combat_seq", "ruvseq"):
                y = log(db.correct_counts(x, obs, method=method, protected="group", **options))
            else:
                y = db.correct(log(x) if scale == "counts" else x, obs, method=method, protected="group", **options).matrix
        except (ValueError, np.linalg.LinAlgError) as exc:
            y, note = log(x) if scale == "counts" else x, str(exc)[:120]
        rmse, gap = errors(y.reindex(columns=truth.columns).fillna(x) if scale != "counts" else y, truth, obs)
        rows.append(dict(scale=scale, kind=kind, strength=strength, batches=batches, confounding=confounding, seed=seed,
                         method=method, rmse=rmse, effect_rmse=gap, note=note))
    return rows


if __name__ == "__main__":
    repeats, workers = (int(v) for v in (sys.argv[2:4] + ["10", "6"][len(sys.argv) - 2:]))
    jobs = list(itertools.product(("log", "counts"), ("batch", "sample"), (0.5, 1.0, 2.0), (2, 4, 8), (0.0, 0.5, 1.0),
                                  range(repeats)))
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = [r for part in pool.imap_unordered(run, jobs) for r in part]
    pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
    print(len(jobs), "datasets")
