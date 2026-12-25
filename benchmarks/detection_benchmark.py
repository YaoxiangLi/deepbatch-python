"""Benchmark of the detection methods: false alarms without a batch effect, and power with one.

Usage: python detection_benchmark.py OUT.csv [--repeats 10] [--workers 8] [--real FOLDER]

Rules, set before the first run:
- Every method sees the same data and is told batch and group. Many methods ignore the group; that is part of the test.
- A method raises an alarm if its p-value is 0.05 or less, or if any feature has an adjusted p-value below 0.05.
- False alarms are counted where no batch effect exists. In half of the simulated designs batch and group are related.
- Power is counted where a batch effect exists. It means little for a method with many false alarms.
- Separation works for methods without a p-value too: the chance that the method's number is higher for a dataset with
  a batch effect than for one without, in the same design. 0.5 is guessing.
- Real data without a batch effect: a few samples of one real batch, split into two at random. Real data with one: as many
  samples of two real batches.
"""
import argparse
import itertools
import multiprocessing as mp
import warnings
import zlib

import numpy as np
import pandas as pd

import deepbatch as db
from correction_benchmark import DEVELOPMENT, EXTRA, HELD_OUT, load_real, make

# Method: (its number, higher for a stronger batch effect; its p-value or count of features).
READ = {"adaptive": ("dense_r2", "omnibus_p"), "permanova": ("permanova_F", "permanova_p"),
        "variance": ("adjusted_batch_share_remaining", None), "pcr": ("adjusted_batch_share_remaining", None),
        "dispersion": ("F", "p_value"), "silhouette": ("mean_silhouette", None),
        "feature_f": ("features_below_q05", "features_below_q05"),
        "feature_scale": ("features_below_q05", "features_below_q05"),
        "kruskal": ("features_below_q05", "features_below_q05"), "gpca": ("delta", "p_value"),
        "energy": ("energy_r2", "p_value"), "anosim": ("anosim_r", "p_value"), "mmd": ("mmd2", "p_value"),
        "lisi": ("median_lisi", None), "knn_rejection": ("rejection_rate", None), "pvca": ("batch", None),
        "sva_factors": ("batch_r2", None), "classifier": ("balanced_accuracy", "p_value")}


def grid():
    for scale, effect, strength, batches, size, confounding in itertools.product(
            ("continuous", "counts"), ("null", "sparse", "dense", "random", "scale", "noise"), (0.25, 0.5, 1.0),
            (2, 4, 8), (12, 32), (0.0, 0.5)):
        if (effect == "null" and strength != 1.0) or (scale == "counts" and effect in ("random", "noise")):
            continue
        yield dict(scale=scale, effect=effect, strength=strength, batches=batches, subjects_per_batch=size,
                   confounding=confounding, features=200)


def simulated(config, seed):
    """Data as in the correction benchmark. 'noise' leaves the means alone and makes later batches noisier."""
    noisy = config["effect"] == "noise"
    x, truth, obs = make({**config, "effect": "null"} if noisy else config, seed)
    if noisy:
        centre = truth.groupby(obs.group).transform("mean")
        x = centre + (truth - centre).mul(1 + config["strength"] * obs.batch.astype(int) / (config["batches"] - 1), axis=0)
    return x, obs


def real(x, obs, effect, size, seed):
    """`size` samples of each of two batches, or of two random halves of one batch."""
    rng = np.random.default_rng(seed)
    group = obs.group if "group" in obs else pd.Series("all", obs.index)
    if effect == "null":
        counts = obs.batch.value_counts()
        if counts.max() < 2 * size:
            raise ValueError("No batch has enough samples to split.")
        rows = obs.index[(obs.batch == rng.choice(counts.index[counts >= 2 * size])).to_numpy()]
        order = pd.Series(rng.permutation(len(rows)), rows).sort_values()
        side = np.where(order.groupby(group[order.index]).cumcount() % 2 == 0, "x", "y")
        new = pd.DataFrame({"batch": side, "group": group[order.index]}, order.index).groupby("batch").head(size)
        new = new[new.groupby("group").batch.transform("nunique") == 2]
    else:
        pair = rng.choice(obs.batch.unique(), 2, replace=False)
        shared = set.intersection(*(set(group[obs.batch == b]) for b in pair))
        keep = obs[obs.batch.isin(pair) & group.isin(shared)]
        rows = [i for b in pair for i in rng.permutation(keep.index[keep.batch == b])[:size]]
        new = pd.DataFrame({"batch": obs.batch[rows], "group": group[rows]})
    y = x.loc[new.index]
    return y.loc[:, y.std() > 0], new


def score(x, obs, seed):
    protected = "group" if obs.group.nunique() > 1 else ()
    found = db.detect(x, obs, protected=protected, methods=[m for m in READ if m != "permanova"], permutations=199, seed=seed)
    t = found.table[found.table.status == "ok"].set_index(["method", "metric"]).value
    for m, (number, alarm) in READ.items():
        source = "adaptive" if m == "permanova" else m
        value = t.get((source, number), np.nan)
        a = np.nan if alarm is None else t.get((source, alarm), np.nan)
        flag = np.nan if np.isnan(a) else float(a > 0 if alarm == "features_below_q05" else a <= 0.05)
        yield {"method": m, "value": -value if m == "lisi" else value, "alarm": flag}


DATA = {}


def run(job):
    warnings.simplefilter("ignore")
    kind, setting, seed = job
    if kind == "simulated":
        x, obs = simulated(setting, seed)
    else:
        name = setting["dataset"]
        if name not in DATA:
            DATA[name] = load_real(FOLDER, name)
    try:
        if kind == "real":
            x, obs = real(*DATA[name], setting["effect"], setting["size"], [seed, zlib.crc32(name.encode())])
        return [{"kind": kind, **setting, "seed": seed, **r} for r in score(x, obs, seed)]
    except ValueError as exc:
        return [{"kind": kind, **setting, "seed": seed, "note": str(exc)[:150]}]


def start(folder):
    global FOLDER
    FOLDER = folder


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("--repeats", type=int, default=10)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--real")
    a = a.parse_args()
    jobs = [("simulated", c, s) for c in grid() for s in range(a.repeats)]
    if a.real:
        for name in DEVELOPMENT | HELD_OUT | EXTRA:
            jobs += [("real", {"dataset": name, "effect": e, "size": n}, s) for e in ("null", "batch") for n in (4, 6, 10)
                     for s in range(3 * a.repeats)]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
    with mp.get_context("spawn").Pool(a.workers, start, (a.real,)) as pool:
        rows = [r for part in pool.imap_unordered(run, jobs, chunksize=4) for r in part]
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(len(jobs), "datasets")


if __name__ == "__main__":
    main()
