"""Benchmark that decides the default correction method.

Rules, fixed before any result was seen:
- Seeds below 1000 are for development; the deciding run uses seeds from 1000.
- Every method sees the same data. Errors are taken on study samples only, against
  the same data simulated without a batch effect, relative to no correction.
- A method that refuses or fails counts as no correction for that dataset, and
  its refusals are reported.
- Development data (seeds below 1000 and the DEVELOPMENT sets) may be used for tuning.
  The HELD_OUT sets are only checked for loading until the deciding run.
- Every score is an error divided by the error without correction, on a log scale.
  Simulations use the error in values. Real sets use the scores in `real`; scores are
  averaged within a set first, then over sets, so that each set counts once.
- The best existing method has the lowest mean of the simulated and held-out averages.
- A new method becomes the default only if it is no worse than that method on the
  simulated average and on the held-out average, and changes data without a batch
  effect by less than 5% of the spread, on average, in simulations and in real batches
  split at random. Otherwise the best existing method is the default.
- Methods needing QC samples and run order are ranked separately.

Usage: python correction_benchmark.py OUT.jsonl [--seeds 0:1] [--workers N]
       [--minutes M] [--limit N] [--real DIR] [--sets development|held_out] [--check]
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
        if method == "conqur":  # Works on counts, which follow from the log-ratios because every sample has zeros.
            counts = (0.5 * np.exp(x.sub(x.min(axis=1), axis=0)) - 0.5).round().astype(int)
            y = clr(db.correct_counts(counts.loc[:, counts.any()], obs, method=method, protected=protected))
            return y.reindex(columns=x.columns).fillna(x), {"method": method, "used": method, "note": "",
                                                             "seconds": time.perf_counter() - start}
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


# Name: (data type, protected columns, scores). 'effect' names the two groups to contrast.
DEVELOPMENT = {
    "quartet": (None, ["group"], {"effect": ("D5", "F7")}),
    "mouse": ("proteomics", ["group"], {"effect": ("CD", "HF"), "replicate": True}),
    "serrf": (None, [], {"rsd": ["validate"]})}
HELD_OUT = {
    "seqc": ("rnaseq", ["group"], {"effect": ("A", "B")}),
    "ecoli": ("proteomics", ["group"], {"effect": ("Glu", "Pyr")}),
    "mtbls79": ("metabolomics", ["group"], {"effect": ("C", "S"), "replicate": True}),
    "ff4": ("metabolomics", [], {"rsd": ["QC1", "QC2", "QC3"]}),
    "threebatch": ("metabolomics", [], {"rsd": ["Ref"]})}
# Added after the default was chosen, so they played no part in that decision.
EXTRA = {
    "atac": ("atac", [], {"replicate": True}),  # Donors are the batches; the same cell type counts as a repeat.
    "crc": (None, ["group"], {"effect": ("CRC", "control")}),
    "digestion": (None, ["group"], {"effect": ("0-0.5", "1-2")})}


def load_counts(folder, name):
    """Raw counts and sample information of a dataset in EXTRA."""
    folder = Path(folder)
    if name == "atac":
        raw = pd.read_csv(folder / "atac.txt.gz", sep="\t", nrows=60000)
        raw = raw.set_index(raw.Chr + ":" + raw.Start.astype(str) + "-" + raw.End.astype(str)).filter(regex="^Donor")
        parts = raw.columns.str.extract(r"Donor(\d+)-([A-Za-z0-9]+)-")
        obs = pd.DataFrame({"batch": "donor" + parts[0].to_numpy(), "group": parts[1].to_numpy()}, raw.columns)
        obs["group"] = obs.group.replace("Nkcell", "NK")
        obs = obs[obs.batch.map(obs.batch.value_counts()) >= 4]
        obs = obs[obs.groupby("group").batch.transform("nunique") >= 2]
        obs["sample"] = obs.group
        return raw[obs.index].T, obs
    source = folder / "microbiome" / {"crc": "crc", "digestion": "ad"}[name]
    obs = pd.read_csv(source / "meta.csv", index_col=0)
    obs.columns = ["batch", "group"]
    return pd.read_csv(source / "counts.csv", index_col=0), obs


def clr(counts):
    """Centred log-ratios of counts plus a half."""
    y = np.log(counts + 0.5)
    return y.sub(y.mean(axis=1), axis=0)


def load_real(folder, name):
    """Analysis-scale values and sample information of one public dataset."""
    folder = Path(folder)
    if name == "quartet":
        d = db.load_dataset("quartet-rna", cache=folder)
        return d.matrix, d.obs[["batch", "group"]].astype(str)
    if name == "serrf":
        d = db.load_dataset("serrf", cache=folder / "sf")
        x = d.analysis()
        return x.loc[:, x.notna().all()], d.obs.assign(sample=d.obs.type)[["batch", "sample", "order", "reference"]]
    if name in EXTRA and name != "atac":
        counts, obs = load_counts(folder, name)
        return clr(counts), obs
    if name == "atac":
        x, obs = load_counts(folder, name)
    elif name == "mouse":
        x = pd.read_csv(folder / "pb_x.csv", index_col=0).T
        obs = pd.read_csv(folder / "pb_a.csv").set_index("FullRunName").loc[x.index]
        obs = obs.assign(batch=obs.MS_batch, group=obs.Diet, sample=obs.EarTag)[["batch", "group", "sample"]]
    else:
        x = pd.read_csv(folder / "heldout" / f"{name}_x.csv.gz", index_col=0).T
        obs = pd.read_csv(folder / "heldout" / f"{name}_obs.csv", index_col=0).loc[x.index]
        x.columns = x.columns.astype(str)
    p = db.prepare(x, obs, (DEVELOPMENT | HELD_OUT | EXTRA)[name][0])
    y = p.matrix
    if y.shape[1] > 2000:  # Keeps the slow methods affordable.
        y = y.iloc[:, np.sort(np.random.default_rng(0).choice(y.shape[1], 2000, replace=False))]
    return y, p.obs


def unbalanced(obs, groups, rng):
    """Mark samples so that every batch favours one group; the rest give the truth."""
    use = np.ones(len(obs), bool)
    batches = list(pd.unique(obs.batch))
    favours = rng.permutation(np.arange(len(batches)) % 2)
    for b, f in zip(batches, favours):
        for g, group in enumerate(groups):
            i = np.flatnonzero((obs.batch == b) & (obs.group == group))
            keep = min(max(1, round((0.75 if g == f else 0.25) * len(i))), len(i) - 1)
            use[rng.permutation(i)[max(keep, 0):]] = False
    return use


def real_jobs(folder, sets, seeds):
    for name, (_, protected, scores) in sets.items():
        x, obs = load_real(folder, name)
        methods = GENERAL + (WITH_QC if "reference" in obs else ["waveica"]) + (["conqur"] if name in ("crc", "digestion") else [])
        for m in methods:
            for score, detail in scores.items():
                for seed in seeds if score == "effect" else [0]:
                    yield name, x, obs, protected, score, detail, seed, m
            if protected:
                for seed in seeds:
                    yield name, x, obs, protected, "null", None, seed, m


def real(job):
    """One score, lower is better.

    effect: error in a group difference estimated from an unbalanced part of the samples,
      against the mean within-batch difference among the samples left out.
    replicate: share of other samples, from any batch, that lie closer to a sample than
      its own repeat in another batch does. Methods are not told about the repeats.
    rsd: relative standard deviation of materials whose identity no method is told.
    null: change caused by correcting one real batch split into two at random.
    """
    name, x, obs, protected, score, detail, seed, method = job
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    if score == "effect":
        use = unbalanced(obs, detail, rng)
        rest, info = x[~use], obs[~use]
        x, obs = x[use], obs[use]
    elif score == "null":
        obs = obs[obs.batch == rng.choice(obs.batch.value_counts().index[:3])].copy()
        order = rng.permutation(len(obs))
        obs["batch"] = np.where(pd.Series(order).groupby(obs.group.to_numpy()).rank() % 2 == 0, "x", "y")
        x = x.loc[obs.index]
        obs = obs[obs.groupby("group").batch.transform("nunique") == 2]
        x = x.loc[obs.index]
    y, row = attempt(method, x, obs, protected)
    if score == "effect":
        def gap(d, o):
            return d[(o.group == detail[0]).to_numpy()].mean() - d[(o.group == detail[1]).to_numpy()].mean()
        truth = [gap(rest[(info.batch == b).to_numpy()], info[info.batch == b]) for b in pd.unique(info.batch)]
        value = np.sqrt(((gap(y, obs) - pd.concat(truth, axis=1).mean(axis=1)) ** 2).mean())
    elif score == "replicate":
        keep = ~obs.reference.to_numpy(bool) if "reference" in obs else np.ones(len(y), bool)
        z, ids, b = y.to_numpy()[keep], obs["sample"].to_numpy()[keep], obs.batch.to_numpy()[keep]
        norms = (z ** 2).sum(1)
        d = norms[:, None] + norms - 2 * z @ z.T
        ranks = {}
        for i, j in zip(*np.nonzero((ids[:, None] == ids) & (b[:, None] != b))):
            other = d[i, ids != ids[i]]
            ranks.setdefault(ids[i], []).append(((other < d[i, j]).sum() + 1) / (len(other) + 1))
        value = np.mean([np.mean(v) for v in ranks.values()])  # Each hidden sample counts once.
    elif score == "rsd":
        kinds = [2 ** y[(obs["sample"] == m).to_numpy()] for m in detail]
        value = np.mean([(100 * v.std() / v.mean()).median() for v in kinds])
    else:
        value = np.sqrt(((y - y.mean() - x + x.mean()) ** 2).to_numpy().mean() / x.var(ddof=0).mean())
    return {"kind": "real", "dataset": name, "score": score, "seed": seed, "value": float(value), **row}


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
    a.add_argument("--sets", choices=("development", "held_out", "extra"), default="development")
    a.add_argument("--check", action="store_true", help="only load the real sets and print their shapes")
    a = a.parse_args()
    sets = {"development": DEVELOPMENT, "held_out": HELD_OUT, "extra": EXTRA}[a.sets]
    if a.check:
        for name in sets:
            x, obs = load_real(a.real, name)
            print(name, x.shape, "batches", obs.batch.nunique(), {c: obs[c].nunique() for c in obs if c != "batch"})
        return
    lo, hi = map(int, a.seeds.split(":"))
    jobs = [(c, s, m) for s in range(lo, hi) for c in grid() for m in GENERAL + WITH_QC]
    # A shuffled order keeps every setting covered if time runs out.
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))][:a.limit]
    if a.real:
        jobs = list(real_jobs(a.real, sets, range(lo, hi))) + jobs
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
