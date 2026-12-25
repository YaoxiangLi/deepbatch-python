"""Apply the rules of correction_benchmark.py to its output.

Usage: python decide_default.py RESULTS.jsonl [CANDIDATE] [SUMMARY.csv]
"""
import sys

import numpy as np
import pandas as pd

GENERAL = ["none", "auto", "limma", "combat", "center_mean", "center_median", "zscore", "quantile", "eigenms", "sva"]
SETTING = ["scale", "effect", "strength", "batches", "subjects_per_batch", "confounding", "features", "seed"]


def relative(d, key, value):
    """Log error relative to no correction, one row per dataset and one column per method."""
    w = d.pivot(index=key, columns="method", values=value)
    w = np.log(w.clip(lower=1e-12))
    return w.sub(w["none"], axis=0)


def summary(table, paired, real, with_qc, rsd):
    """Every number the decision rests on, in one long table."""
    def long(wide, part, setting, count):
        return pd.DataFrame([dict(part=part, setting=setting(i), method=m, value=v, datasets=count(i))
                             for i, row in wide.iterrows() for m, v in row.items() if pd.notna(v)])
    kinds, qc = paired.groupby(["scale", "effect"]), with_qc.groupby("effect")
    return pd.concat([
        long(np.exp(table[["simulated", "held_out", "both"]]).T, "average relative error", str,
             lambda i: {"simulated": len(paired), "held_out": real.reset_index().dataset.nunique()}.get(i, "")),
        long(table[["null_simulated", "null_real"]].T, "change without a batch effect", str, lambda i: ""),
        long(np.exp(kinds.mean()), "simulated relative error", " ".join, lambda i: kinds.size()[i]),
        long(np.exp(real.groupby(["dataset", "score"]).mean()), "held-out relative error", " ".join, lambda i: 1),
        long(np.exp(qc.mean()), "relative error with QC samples", str, lambda i: qc.size()[i]),
        long(rsd.T, "RSD of hidden materials (%)", str, lambda i: 1)]).round(4)


def main(path, candidate="shrink", save=None):
    d = pd.read_json(path, lines=True)
    general = [*GENERAL, candidate]
    s, r = d[d.kind == "simulated"], d[d.kind == "real"]
    sim = relative(s[s.effect != "null"], SETTING, "rmse")
    paired = sim[general].dropna()  # The same datasets for every method.
    scored = r[(r.score != "null") & r.method.isin(general)]
    real = relative(scored, ["dataset", "score", "seed"], "value")[general]
    if real.isna().any().any():
        print("Incomplete real scores:\n", real[real.isna().any(axis=1)])
    by_set = real.groupby(["dataset", "score"]).mean().groupby("dataset").mean()
    table = pd.DataFrame({"simulated": paired.mean(), "held_out": by_set.mean()})
    table["both"] = table.mean(axis=1)
    null = s[s.effect == "null"]
    table["null_simulated"] = (null.rmse / null.spread).groupby(null.method).mean()
    empty = r[r.score == "null"]
    table["null_real"] = empty.groupby(["method", "dataset"]).value.mean().groupby("method").mean()
    best = table.both.drop(candidate).idxmin()
    c, b = table.loc[candidate], table.loc[best]
    checks = {"no worse on simulations": c.simulated <= b.simulated, "no worse on held-out sets": c.held_out <= b.held_out,
              "simulated null change below 5%": c.null_simulated < 0.05, "real null change below 5%": c.null_real < 0.05}
    shown = table.copy()
    shown[["simulated", "held_out", "both"]] = np.exp(shown[["simulated", "held_out", "both"]])
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"{len(paired)} simulated datasets completed by every general method\n", shown.sort_values("both").round(3))
    print("\nHeld-out sets\n", np.exp(real.groupby(["dataset", "score"]).mean()).round(3).T)
    print(f"\nBest existing method: {best}")
    for name, passed in checks.items():
        print(f"  {candidate}: {name}: {'yes' if passed else 'NO'}")
    print("Default:", candidate if all(checks.values()) else best)
    diff = (paired[candidate] - paired[best])
    half = 1.96 * diff.std() / len(diff) ** 0.5
    print(f"{candidate} / {best}, simulated: {np.exp(diff.mean()):.3f} "
          f"({np.exp(diff.mean() - half):.3f} to {np.exp(diff.mean() + half):.3f})")
    print("\nSimulated error by type of batch effect\n",
          np.exp(paired.groupby(["scale", "effect"]).mean()).round(2).T)
    with_qc = [m for m in ["none", "ratio", "qc_drift", "qc_spline", "qc_rfsc", "serrf", "waveica"] if m in sim]
    q = sim.loc[sim.index.get_level_values("subjects_per_batch") == 32, with_qc].dropna()
    print(f"\nMethods using QC samples, {len(q)} simulated datasets with 32 samples per batch\n",
          np.exp(q.groupby("effect").mean()).round(2).T)
    k = r[(r.score == "rsd") & r.method.isin(with_qc)]
    rsd = k.pivot(index="method", columns="dataset", values="value")
    print("\nHidden materials, RSD in %\n", rsd.round(1))
    if save:
        summary(table, paired, real, q, rsd).to_csv(save, index=False)
    print("\nRefusals\n", d[d.note != ""].groupby(["method", "kind"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main(*sys.argv[1:])
