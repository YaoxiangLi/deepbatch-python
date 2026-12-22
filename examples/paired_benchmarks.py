"""Run from the source distribution; set RSCRIPT to the local Rscript if needed."""
import os
from pathlib import Path
import pandas as pd
from deepbatch import benchmark_correction, benchmark_evaluation, load_dataset, simulate

OUT = Path(__file__).resolve().parent
EVALUATORS = ("variance", "pc", "robust_pc", "feature_f", "silhouette", "adaptive")


def main():
    rows = []
    def score(data, dataset, scale, effect, seed, protected, limit):
        for task, fun in [("evaluation", benchmark_evaluation), ("correction", benchmark_correction)]:
            options = dict(methods=EVALUATORS, permutations=99, seed=seed) if task=="evaluation" else {}
            result = fun(data, protected=protected, max_features=limit, **options)
            rows.append(result.assign(task=task, dataset=dataset, scale=scale, effect=effect, seed=seed))
    for name in ("quartet-rna", "cellbench", "serrf"):
        data = load_dataset(name, rscript=os.environ.get("RSCRIPT", "Rscript"))
        cov = {"quartet-rna": ("group",), "cellbench": ("group", "mRNA_amount"), "serrf": ()}[name]
        score(data, name, data.scale, "real", 0, cov, 500)
    for scale in ("continuous", "counts", "methylated"):
        for effect in ("null", "dense", "sparse", "scale", "drift"):
            for seed in range(20):
                data = simulate(dict(scale=scale, effect=effect), seed)
                score(data, "simulation", scale, effect, seed, ("group",), None)
    for label, config in [("repeated_visits", dict(visits=2)),
                          ("imbalanced", dict(confounding=.8)),
                          ("dropout", dict(effect="dropout", scale="counts"))]:
        for seed in range(20):
            data = simulate(config, seed)
            score(data, "simulation", data.observed.scale, label, seed, ("group",), None)
    pd.concat(rows, ignore_index=True).to_csv(OUT/"paired_results.csv", index=False)


if __name__ == "__main__":
    main()

