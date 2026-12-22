"""Known-truth evaluation, using independent simulation runs for Monte Carlo SEs."""
import argparse
from itertools import product
from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd

from deepbatch import fit_batch


def simulate(n, p, fraction, strength, rng, repeats):
    """Fixed design; population moments average uniformly over its observed rows."""
    half = n // 2
    count = round(half * fraction)
    group = pd.Series(np.repeat([0, 1], half), name="group")
    batch = pd.Series([1] * (half - count) + [0] * count
                      + [1] * count + [0] * (half - count))
    g = group.to_numpy()[:, None]
    shift = np.full(p, {"null": 0., "weak": 0.3, "strong": 1.2, "sparse": 0.}[strength])
    hits = p // 20
    if strength == "sparse":
        shift[:hits] = 1.2
    technical = batch.to_numpy()[:, None] * shift
    signal = g * np.linspace(0.2, 1, p) + technical
    # Removing the true mean within each biological group projects out the
    # protected design. Each feature has unit conditional noise variance.
    unique = technical - pd.DataFrame(technical).groupby(group).transform("mean").to_numpy()
    batch_power = np.mean(unique ** 2)
    target_remaining = batch_power / (1 + batch_power)
    target_total = batch_power / (1 + np.var(signal, axis=0).mean())
    covariates = group.to_frame()
    rows = []
    for _ in range(repeats):
        fit = fit_batch(pd.DataFrame(signal + rng.normal(size=signal.shape)), batch, covariates)
        pair = fit.batch_contrast(1, 0)
        scores = fit.global_scores
        row = {
            "total_error": scores.batch_share_total - target_total,
            "remaining_error": scores.batch_share_remaining - target_remaining,
            "adjusted_error": scores.adjusted_batch_share_remaining - target_remaining,
            "coverage": ((pair.lower <= shift) & (shift <= pair.upper)).mean(),
        }
        if strength == "sparse":
            top = fit.features.partial_r2.nlargest(hits).index
            row["recall_at_k"] = np.mean(top < hits)
        rows.append(row)
    summary = {"n": n, "p": p, "case_fraction_B": fraction, "signal": strength,
               "true_total": target_total, "true_remaining": target_remaining}
    for name, values in pd.DataFrame(rows).items():
        vals = values.to_numpy()
        if name.endswith("_error"):
            prefix = name.removesuffix("_error")
            mse = np.mean(vals ** 2)
            rmse = np.sqrt(mse)
            summary[prefix + "_bias"] = vals.mean()
            summary[prefix + "_bias_mcse"] = vals.std(ddof=1) / np.sqrt(repeats)
            summary[prefix + "_rmse"] = rmse
            summary[prefix + "_rmse_mcse"] = (
                (vals ** 2).std(ddof=1) / (2 * rmse * np.sqrt(repeats)) if rmse else 0.
            )
        else:
            summary[name] = vals.mean()
            summary[name + "_mcse"] = vals.std(ddof=1) / np.sqrt(repeats)
    return summary


def scaling(seed):
    """Peak traced allocations during fitting, excluding the prebuilt inputs."""
    rng = np.random.default_rng(seed)
    rows = []
    for n, p in [(200, 100), (1000, 100), (1000, 1000), (2000, 2000)]:
        y = pd.DataFrame(rng.normal(size=(n, p)))
        batch = pd.Series(np.arange(n) % 4)
        durations, peaks = [], []
        for _ in range(3):
            tracemalloc.start()
            start = perf_counter()
            fit_batch(y, batch)
            durations.append(perf_counter() - start)
            peaks.append(tracemalloc.get_traced_memory()[1] / 2 ** 20)
            tracemalloc.stop()
        rows.append((n, p, np.median(durations), max(peaks)))
    return pd.DataFrame(rows, columns=["n", "p", "median_seconds", "peak_traced_MiB"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--scaling", action="store_true")
    args = parser.parse_args()
    if args.scaling:
        print(scaling(args.seed).to_string(index=False))
    else:
        if args.repeats < 2:
            parser.error("At least two independent repeats are needed for Monte Carlo SEs.")
        rng = np.random.default_rng(args.seed)
        scenarios = product((40, 120), (20, 100), (0.5, 0.8), ("null", "weak", "strong", "sparse"))
        results = [simulate(n, p, f, s, rng, args.repeats) for n, p, f, s in scenarios]
        print(pd.DataFrame(results).to_csv(index=False, float_format="%.7g"), end="")

