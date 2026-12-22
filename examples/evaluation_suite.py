"""Compare estimators on matched targets. Optionally resample measured QC residuals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from deepbatch import fit_batch, guided_pca, pc_batch_share, reference_contrast


def qc_residuals(path):
    """Center within each export, then scale features before resampling whole rows."""
    frames = []
    for f in sorted(path.glob("*_area.txt")):
        raw = pd.read_csv(f, sep="\t", low_memory=False)
        mask = raw.iloc[:, :2].astype(str).apply(lambda c: c.str.contains("nist", case=False)).any(axis=1)
        x = raw.loc[mask].iloc[:, 3:].apply(pd.to_numeric, errors="coerce")
        x = np.log2(x.loc[:, (x > 0).all()])
        frames.append(x - x.mean())
    if not frames:
        raise ValueError("No exports found.")
    pool = pd.concat(frames, join="inner", ignore_index=True)
    sd = pool.std(ddof=0)
    pool = pool.loc[:, sd > 0] / sd[sd > 0]
    if pool.shape[1] < 40:
        raise ValueError("Need 40 shared varying features.")
    return pool.to_numpy()


def run(repeats=200, seed=2026, pool=None):
    rng = np.random.default_rng(seed)
    records = []
    n, p = 80, 40
    # Batch 1 contains 75% of cases and 25% of controls.
    b = pd.Series([0]*30 + [1]*10 + [0]*10 + [1]*30)
    g = pd.Series(np.repeat([0, 1], n // 2), name="condition")
    ref_b = pd.Series(np.repeat([0, 1], 12))
    designs = ["clean", "injection_outliers", "reference_mismatch", "null"]
    if pool is not None:
        designs.append("resampled_residuals")
    for scenario in designs:
        for run_id in range(repeats):
            shift = np.linspace(0.3, 1.5, p) if scenario != "null" else np.zeros(p)
            technical = b.to_numpy()[:, None] * shift
            signal = technical + g.to_numpy()[:, None] * np.linspace(0.2, 1., p)
            noise = rng.normal(size=(n + len(ref_b), p))
            if scenario == "resampled_residuals":
                cols = rng.choice(pool.shape[1], p, replace=False)
                noise = pool[rng.integers(len(pool), size=len(noise))][:, cols]
            y = signal + noise[:n]
            refs = noise[n:] + ref_b.to_numpy()[:, None] * shift
            if scenario == "injection_outliers":
                # Contamination is outside the clean target. A common loading
                # models an aberrant injection that affects many features together.
                idx = rng.choice(n, 4, replace=False)
                y[idx] += rng.choice([-1, 1], 4)[:, None] * 9
            if scenario == "reference_mismatch":
                refs += ref_b.to_numpy()[:, None] * 0.8
            x = pd.DataFrame(y)
            fit = fit_batch(x, b, g.to_frame())
            # Bernoulli batch variance within either condition is 0.75 * 0.25.
            power = 0.75 * 0.25 * np.mean(shift ** 2)
            target = power / (1 + power)
            estimates = {
                "raw_partial": fit.global_scores.batch_share_remaining,
                "adjusted_partial": fit.global_scores.adjusted_batch_share_remaining,
                "pc90_adjusted": pc_batch_share(x, b, g.to_frame()).adjusted_batch_share_remaining,
                "clipped_pc90_adjusted": pc_batch_share(x, b, g.to_frame(),
                                                        clip_mad=3).adjusted_batch_share_remaining,
            }
            for name, estimate in estimates.items():
                records.append((scenario, run_id, "clean_full_space_share", name,
                                (estimate - target) ** 2))
            contrasts = reference_contrast(x, b, pd.DataFrame(refs), ref_b,
                                           target=1, baseline=0, protected=g.to_frame())
            for name in ["study", "reference_mean", "reference_median", "combined"]:
                records.append((scenario, run_id, "assay_unit_shift", name,
                                np.mean((contrasts[name] - shift) ** 2)))
    errors = pd.DataFrame(records, columns=["scenario", "run", "target", "method", "mse"])
    summary = errors.groupby(["scenario", "target", "method"]).mse.agg(["mean", "std", "size"])
    summary["rmse"] = np.sqrt(summary["mean"])
    summary["mcse"] = summary["std"] / (2 * summary.rmse * np.sqrt(summary["size"]))
    return summary[["size", "rmse", "mcse"]].reset_index()


def detection(repeats, seed):
    rng = np.random.default_rng(seed)
    b = pd.Series(np.repeat([0, 1], 24))
    rows = []
    for shift in [0, 0.6]:
        hits = {"guided_pca": [], "euclidean_permanova": []}
        for _ in range(repeats):
            x = pd.DataFrame(rng.normal(size=(48, 20)) + b.to_numpy()[:, None] * shift)
            perm_seed = int(rng.integers(2**32))
            test = guided_pca(x, b, permutations=99, seed=perm_seed)
            hits["guided_pca"].append(test.p_value <= 0.05)
            # With two equal groups and fixed total SS, the one-way Euclidean
            # pseudo-F is monotone in squared distance between group means.
            labels = b.to_numpy() * 2 - 1
            generator = np.random.default_rng(perm_seed)
            shuffled = np.stack([generator.permutation(labels) for _ in range(99)])
            observed = np.sum((labels @ x.to_numpy()) ** 2)
            null = np.sum((shuffled @ x.to_numpy()) ** 2, axis=1)
            hits["euclidean_permanova"].append((1 + np.sum(null >= observed)) / 100 <= 0.05)
        for name, rejected in hits.items():
            rate = np.mean(rejected)
            rows.append((shift, name, repeats, rate, np.std(rejected, ddof=1) / np.sqrt(repeats)))
    return pd.DataFrame(rows, columns=["injected_shift", "method", "repeats", "rejection_rate", "mcse"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path)
    parser.add_argument("--repeats", default=200, type=int)
    parser.add_argument("--seed", default=2026, type=int)
    parser.add_argument("--detection", action="store_true")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Need at least two independent repeats.")
    if args.detection:
        result = detection(args.repeats, args.seed)
    else:
        result = run(args.repeats, args.seed, qc_residuals(args.exports) if args.exports else None)
    print(result.to_csv(index=False, float_format="%.7g", lineterminator="\n"), end="")

