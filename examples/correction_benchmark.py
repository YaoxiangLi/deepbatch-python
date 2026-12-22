"""Benchmark that decides the default correction method.

Rules, fixed before any result was seen:
- Seeds below 1000 are for development; the deciding run uses seeds from 1000.
- Every method sees the same data. Errors are taken on study samples only, against
  the same data simulated without a batch effect, relative to no correction.
- A method that refuses or fails counts as no correction for that dataset, and
  its refusals are reported.
- A new method becomes the default only if its mean log relative error is no worse
  than that of the best existing method, and it leaves null data nearly unchanged
  (relative change below 5% of the measurement spread). Otherwise the best existing
  method is the default.
- Methods needing QC samples and run order are ranked separately.

Usage: python correction_benchmark.py OUT.jsonl [--seeds 0:1] [--workers N]
       [--minutes M] [--limit N] [--real DIR]
"""
import argparse
import itertools
import json
import multiprocessing as mp
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import deepbatch as db

GENERAL = ["none", "auto", "limma", "shrink", "combat", "center_mean", "center_median", "zscore", "quantile",
           "eigenms", "sva"]
WITH_QC = ["ratio", "qc_drift", "qc_spline", "qc_rfsc", "serrf", "waveica"]


def grid():
    """Simulated settings; 'random' draws a separate normal shift for every batch and feature."""
    for scale, effect, strength, batches, size, confounding, features in itertools.product(
            ("continuous", "counts"), ("null", "random", "sparse", "dense", "drift", "scale"), (0.5, 1.0, 2.0),
            (2, 4, 8), (12, 32), (0.0, 0.5, 1.0), (200,)):
        if (effect == "null" and strength != 1.0) or (effect == "random" and scale == "counts"):
            continue
        yield dict(scale=scale, effect=effect, strength=strength, batches=batches, subjects_per_batch=size,
                   confounding=confounding, features=features)
    for batches, size in ((2, 32), (4, 32), (8, 32)):  # Shows how run time grows with features.
        yield dict(scale="continuous", effect="dense", strength=1.0, batches=batches, subjects_per_batch=size,
                   confounding=0.0, features=1000)


def make(config, seed):
    """Observed values, the same values without batch effects, and sample information."""
    key = zlib.crc32(json.dumps(config, sort_keys=True).encode())
    seed = int(np.random.SeedSequence([key, seed]).generate_state(1)[0])
    c = dict(config)
    if c["effect"] == "random":
        c["effect"] = "null"
    s = db.simulate(c, seed=seed)
    obs = s.observed.obs.copy()
    x, truth = (d.matrix if config["scale"] == "continuous" else
                np.log2(d.matrix.div(obs.library_size, axis=0) * 1e6 + 1) for d in (s.observed, s.clean))
    batch = obs.batch.astype(int).to_numpy()
    if config["effect"] == "random":
        shift = np.random.default_rng(seed + 1).normal(0, config["strength"] / 2, (config["batches"], x.shape[1]))
        x = x + shift[batch]
    obs["order"] += batch * config["subjects_per_batch"]
    return x, truth, obs


def errors(y, truth, obs):
    study = ~obs.reference.to_numpy()
    y, t = y.to_numpy()[study], truth.to_numpy()[study]
    group = obs.group.to_numpy()[study]
    centred = t - t.mean(0)
    out = {"rmse": np.sqrt(np.mean(((y - y.mean(0)) - centred) ** 2)), "spread": np.sqrt(np.mean(centred ** 2))}
    case, control = group == "case", group == "control"
    if case.any() and control.any():
        gap = (y[case].mean(0) - y[control].mean(0)) - (t[case].mean(0) - t[control].mean(0))
        out["effect_rmse"] = np.sqrt(np.mean(gap ** 2))
    return {k: float(v) for k, v in out.items()}


def attempt(method, x, obs, protected):
    start = time.perf_counter()
    try:
        r = db.correct(x, obs, method=method, protected=protected)
        y, used, note = r.matrix, r.method, ""
    except (ValueError, ImportError, np.linalg.LinAlgError) as exc:
        y, used, note = x, "none", f"{type(exc).__name__}: {exc}"[:200]
    return y, {"method": method, "used": used, "note": note, "seconds": time.perf_counter() - start}


def simulated(job):
    config, seed, method = job
    x, truth, obs = make(config, seed)
    y, row = attempt(method, x, obs, "group")
    return {"kind": "simulated", **config, "seed": seed, **row, **errors(y, truth, obs)}


def load_real(folder):
    """Two public datasets, each with replicates that no correction is told about."""
    folder = Path(folder)
    d = db.load_dataset("serrf", cache=folder / "sf")
    x = d.analysis()
    x = x.loc[:, x.notna().all()]
    obs = d.obs[["type", "batch", "order"]].copy()
    obs["reference"] = obs.type == "qc"
    yield "serrf", x, obs, ()
    raw = pd.read_csv(folder / "pb_x.csv", index_col=0).T
    meta = pd.read_csv(folder / "pb_a.csv").set_index("FullRunName").loc[raw.index]
    p = db.prepare(raw, meta.assign(batch=meta.MS_batch), "proteomics", normalize="none")
    yield "proteomics", p.matrix, p.obs, "Diet"


def real(job):
    name, x, obs, protected, method = job
    y, row = attempt(method, x, obs, protected)
    out = {"kind": "real", "dataset": name, **row}
    if name == "serrf":  # Repeated validation samples, which are not the QC samples used for correction.
        v = 2 ** y[(obs.type == "validate").to_numpy()]
        out["validation_rsd"] = float((100 * v.std() / v.mean()).median())
    else:  # The same mouse measured in different batches, against different mice.
        z = y.to_numpy()
        r = np.corrcoef(z - z.mean(0))
        i, j = np.triu_indices(len(z), 1)
        ear, b = obs.EarTag.to_numpy(), obs.batch.to_numpy()
        same = (ear[i] == ear[j]) & (b[i] != b[j])
        out["replicate_r"] = float(np.median(r[i, j][same]))
        out["other_r"] = float(np.median(r[i, j][ear[i] != ear[j]]))
    return out


def run(job):
    warnings.simplefilter("ignore")
    return (simulated if isinstance(job[0], dict) else real)(job)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("--seeds", default="0:1")
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--minutes", type=float, default=20)
    a.add_argument("--limit", type=int)
    a.add_argument("--real")
    a = a.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    jobs = [(c, s, m) for s in range(lo, hi) for c in grid() for m in GENERAL + WITH_QC]
    # A shuffled order keeps every setting covered if time runs out.
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))][:a.limit]
    if a.real:
        jobs = [(*d, m) for d in load_real(a.real) for m in GENERAL + WITH_QC] + jobs
    stop, done = time.monotonic() + 60 * a.minutes, 0
    start = time.monotonic()
    with mp.get_context("spawn").Pool(a.workers) as pool, open(a.out, "w") as f:
        results = pool.imap_unordered(run, jobs)
        while done < len(jobs):
            try:
                row = results.next(timeout=max(0.1, stop - time.monotonic()))
            except mp.TimeoutError:
                print("Time limit reached.")
                break
            f.write(json.dumps(row) + "\n")
            f.flush()
            done += 1
        pool.terminate()
    print(f"{done} of {len(jobs)} runs in {time.monotonic() - start:.0f} s with {a.workers} workers.")


if __name__ == "__main__":
    main()
