"""Summarise bulk_benchmark.py and apply the rules for the default method.

The candidate replaces ComBat only if all of these hold:
1. its mean error on simulated studies with a batch effect is lower than that of ComBat;
2. on the real sets, the upper end of the 95% interval of its error relative to ComBat is below 1.05. A set counts once:
   the mean of its scores (effect, replicate, rsd, planted), and the interval is a t interval over sets;
3. it changes data without a batch effect by less than 5% of the spread, on average, simulated and real;
4. for no type of data is its mean error more than 10% above that of ComBat.

Usage: python bulk_decide.py RESULTS.jsonl [CANDIDATE] [SUMMARY.csv]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

import bulk_benchmark as bb

TYPES = {"quartet": "rnaseq", "gfrn": "rnaseq", "crc": "microbiome", "digestion": "microbiome", "serrf": "metabolomics"}


def relative(d, key, value, base="none"):
    """Log error relative to `base`: a row for every study and a column for every method."""
    w = np.log(d.pivot(index=key, columns="method", values=value).clip(lower=1e-12))
    return w.sub(w[base], axis=0)


def interval(v):
    """Mean and 95% t interval of log ratios, as ratios."""
    v = np.asarray(v, float)
    half = t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5
    return tuple(np.exp([v.mean(), v.mean() - half, v.mean() + half]).round(3).tolist())


def by_set(d):
    """Mean log error of every real set and score, relative to no correction."""
    r = d[(d.kind == "real") & d.score.isin(["effect", "replicate", "rsd"])]
    parts = [relative(r, ["dataset", "score", "seed"], "value").groupby(["dataset", "score"]).mean()]
    p = d[d.kind == "planted"]
    if len(p):
        w = relative(p, ["dataset", "donor", "seed"], "rmse").groupby("dataset").mean()
        parts.append(w.set_index(pd.Index(["planted"] * len(w), name="score"), append=True))
    return pd.concat(parts).sort_index()


def some_only(d):
    """Compare methods that suit only part of the studies with ComBat on the same studies, and take them out."""
    key = ["kind", "dataset", "donor", "score", "seed"]
    for k in set(key) - set(d):
        d[k] = np.nan
    size = d.groupby("method").size()
    part = [m for m in d.method.unique() if size[m] < size["none"]]
    rows = []
    for m in part:
        same = d[key + ["method"]][d.method == m].drop(columns="method")
        e = d[d.method.isin([m, "none", "combat"])].merge(same, on=key)
        s = e[(e.kind == "simulated") & (e.effect != "null")]
        z = e[(e.kind == "simulated") & (e.effect == "null")]
        w = relative(s, "seed", "rmse") if len(s) else pd.DataFrame(columns=[m, "combat"], dtype=float)
        sets = by_set(e).groupby("dataset").mean()
        rows.append(dict(method=m, simulated=len(w), error=np.exp(w[m].mean()), combat=np.exp(w.combat.mean()),
                         change=(z.rmse / z.spread)[z.method == m].mean(), real=len(sets),
                         real_error=np.exp(sets[m].mean()), real_combat=np.exp(sets.combat.mean()),
                         refused=(e.note[e.method == m] != "").mean()))
    if rows:
        print("Methods for part of the studies, next to ComBat on the same ones\n",
              pd.DataFrame(rows).set_index("method").round(3), "\n")
    return d[~d.method.isin(part)]


def main(path, candidate="shrink", save=None):
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200)
    d = pd.read_json(path, lines=True, dtype={"dataset": str})
    d = some_only(d)
    order = [m for m in d.method.unique()]
    s = d[d.kind == "simulated"]
    batchy, null = s[s.effect != "null"], s[s.effect == "null"]
    sim, sets = relative(batchy, "seed", "rmse")[order], by_set(d)[order]
    each = sets.groupby("dataset").mean()
    types = pd.Series({n: TYPES.get(n) or (bb.DEVELOPMENT | bb.SEALED)[n][0] or "other" for n in each.index})
    table = pd.DataFrame({
        "simulated": np.exp(sim.mean()), "real": np.exp(each.mean()),
        "null simulated": (null.rmse / null.spread).groupby(null.method).mean(),
        "null real": d[(d.kind == "real") & (d.score == "null")].groupby(["method", "dataset"]).value.mean()
        .groupby("method").mean()}).loc[order]
    print(f"{len(sim)} simulated studies with and {null.seed.nunique()} without a batch effect, {len(each)} real sets")
    print("\nError relative to no correction, and change of data without a batch effect\n", table.round(3))
    print("\nReal sets\n", np.exp(sets).round(3))
    info = batchy.drop_duplicates("seed").set_index("seed")
    for name in ("effect", "size", "units", "strength", "link", "uneven_noise", "hidden", "scale", "missing", "tails"):
        print(f"\nSimulated, by {name}\n", np.exp(sim.groupby(info[name]).mean()).round(3))
    print("\nSimulated error in the group difference\n",
          np.exp(relative(batchy, "seed", "effect_rmse")[order].groupby(info.effect).mean()).round(3))
    print("\nPlain t-test after correction, simulated without drift\n",
          s[s.effect != "drift"].groupby(["link", "method"])[["false_positives", "power", "ranking"]].mean()
          .unstack(0).loc[order].round(3))
    f = d[(d.kind == "real") & (d.score == "false_positives")]
    print("\nReal sets, false positives with invented groups\n",
          f.groupby(["dataset", "method"]).value.mean().unstack()[order].round(3))
    u = d[(d.kind == "real") & (d.score == "predict")]
    u = u.pivot(index="dataset", columns="method", values="value")
    print("\nReal sets, 1 - AUC in an unseen batch\n", u.reindex(columns=order).round(3))
    print("\nRefusals\n", d[d.note != ""].groupby(["method", "kind"]).size().unstack(fill_value=0))
    if candidate in table.index and "combat" in table.index:
        ratio = each[candidate] - each.combat
        worst = np.exp(ratio.groupby(types).mean())
        c, combat = table.loc[candidate], table.simulated.combat
        change = max(c["null simulated"], c["null real"])
        checks = {f"1. simulated {c.simulated:.3f}, ComBat {combat:.3f}": c.simulated < combat,
                  f"2. real, relative to ComBat {interval(ratio)}": interval(ratio)[2] < 1.05,
                  f"3. null {c['null simulated']:.3f} and {c['null real']:.3f}": change < 0.05,
                  f"4. worst type {worst.idxmax()} {worst.max():.3f}": worst.max() <= 1.10}
        print(f"\n{candidate} against ComBat\n", "\n ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items()))
        print("Default:", candidate if all(checks.values()) else "combat")
    if save:
        table.round(4).to_csv(save)


if __name__ == "__main__":
    main(*sys.argv[1:])
