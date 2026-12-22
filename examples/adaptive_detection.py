"""Reproduce the first DeepBatch adaptive location benchmark; print CSV to stdout."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from deepbatch import adaptive_location_test


def benchmark(repeats=300, seed=502):
    rng = np.random.default_rng(seed)
    group = pd.Series(np.repeat([0, 1], 40))
    batch = pd.Series([0] * 30 + [1] * 10 + [0] * 10 + [1] * 30)
    scenarios = {"null": (0, 0), "dense": (80, 0.25), "sparse": (2, 0.9)}
    results = []
    for name, (affected, shift) in scenarios.items():
        trials = []
        for _ in range(repeats):
            # Blocks of eight correlated features, unit marginal noise variance.
            shared = np.repeat(rng.normal(size=(80, 10)), 8, axis=1)
            y = np.sqrt(0.2) * shared + np.sqrt(0.8) * rng.normal(size=(80, 80))
            y += group.to_numpy()[:, None] * np.linspace(-1, 1, 80)
            y[:, :affected] += batch.to_numpy()[:, None] * shift
            trials.append(adaptive_location_test(pd.DataFrame(y), batch, strata=group,
                                                 permutations=199, seed=rng))
        for method, values in pd.DataFrame(trials).items():
            hits = int((values <= 0.05).sum())
            ci = binomtest(hits, repeats).proportion_ci(method="wilson")
            results.append((name, method, repeats, hits / repeats, ci.low, ci.high))
    return pd.DataFrame(results, columns=["scenario", "test", "runs", "rejection_rate", "lower", "upper"])


if __name__ == "__main__":
    print(benchmark().to_csv(index=False, float_format="%.4f", lineterminator="\n"), end="")

