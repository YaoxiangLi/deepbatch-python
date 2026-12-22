"""Run with 'python examples/benchmark.py' after installing deepbatch."""
import numpy as np
import pandas as pd

from deepbatch import fit_batch


def benchmark(seed=24, repeats=200):
    rng = np.random.default_rng(seed)
    rows = []
    group = pd.Series(np.repeat(["control", "case"], 50), name="group")
    case = group.eq("case")
    for n_case_b in (25, 35, 45):
        b = pd.Series([1] * (50 - n_case_b) + [0] * n_case_b
                      + [1] * n_case_b + [0] * (50 - n_case_b))
        for run in range(repeats):
            clean = pd.DataFrame(rng.normal(0, 0.4, (100, 20)) + 0.3 * case.to_numpy()[:, None])
            shift = np.linspace(0, 0.8, clean.shape[1])
            observed = clean + b.to_numpy()[:, None] * shift
            truth = ((observed[case].mean() - observed[~case].mean())
                     - (clean[case].mean() - clean[~case].mean()))
            fit = fit_batch(observed, b, group.to_frame())
            pred = fit.contrast_distortion(group, case="case", control="control")
            corrected = fit.correct(observed, b)
            error = pred.distortion - truth
            residual = (corrected[case].mean() - corrected[~case].mean()
                        - clean[case].mean() + clean[~case].mean())
            rows.append({"case_fraction_in_B": n_case_b / 50, "run": run,
                         "raw_contrast_mse": np.mean(truth ** 2),
                         "distortion_mse": np.mean(error ** 2),
                         "corrected_contrast_mse": np.mean(residual ** 2),
                         "interval_coverage": np.mean((pred.lower <= truth + 1e-12)
                                                      & (truth <= pred.upper + 1e-12))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(benchmark().groupby("case_fraction_in_B").mean().drop(columns="run").round(4))

