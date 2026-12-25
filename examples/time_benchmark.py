"""Processor time of one correction on one core: 128 samples in 4 batches, with 200 and 1,000 features.

Usage: OMP_NUM_THREADS=1 python time_benchmark.py OUT.csv [a,b]    a,b: only these methods
Medians of nine runs. Methods that take longer than a second run once or three times. 'serrf' takes about 20 minutes.
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd

import correction_benchmark as cb
import deepbatch as db

METHODS = ["limma", "combat", "shrink", "drift", "recombat", "center_mean", "center_median", "zscore", "quantile", "eigenms",
           "sva", "ratio", "qc_drift", "qc_spline", "qc_rfsc", "waveica", "serrf"]


def main(out, methods=",".join(METHODS)):
    warnings.simplefilter("ignore")
    rows = []
    for m in methods.split(","):
        for features in (200, 1000):
            study = db.simulate({"batches": 4, "subjects_per_batch": 32, "features": features, "confounding": 0}, seed=1).observed
            obs = study.obs.sort_values(["batch", "order"])
            obs = obs.assign(order=range(len(obs)))  # One long run, as some methods need it.
            x, taken = study.matrix.loc[obs.index], []
            while len(taken) < 9 and sum(taken) < 20:
                start = time.process_time()
                note = cb.attempt(m, x, obs, ["group"])[1]["note"]
                taken.append(time.process_time() - start)
                if note:
                    raise RuntimeError(f"{m}: {note}")
            rows.append(dict(method=m, features=features, seconds=round(float(np.median(taken)), 4), runs=len(taken)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
