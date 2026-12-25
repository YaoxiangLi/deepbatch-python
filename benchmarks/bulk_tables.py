"""Turn the raw results of bulk_benchmark.py into the table behind docs/benchmark.md: bulk_benchmark_results.csv.

Usage: python bulk_tables.py RAW_FOLDER
RAW_FOLDER holds deciding.jsonl, and deciding-python.jsonl and deciding-r.jsonl with methods for part of the studies.
These two ran after the decision and played no part in it. bulk_decide.py applies the rules.

The pooled samples of the two metabolomics sets are the QC samples that some methods learn from. The 'rsd' score of these
methods would judge them on what they were given, so it is left out for them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bulk_benchmark as bb
from bulk_decide import TYPES, by_set, interval, relative

OUT = Path(__file__).with_name("bulk_benchmark_results.csv")
SEVERAL = ["combat", "shrink", "none", "drift"]
LEARN_FROM_QC = ["ratio", "qc_drift", "qc_spline", "qc_rfsc", "serrf"]


def tidy(part, setting, values, n):
    """Rows of the table, from one value for every method."""
    return pd.DataFrame(dict(part=part, setting=setting, method=values.index, value=values.to_numpy(), studies=n))


def read(path):
    d = pd.read_json(path, lines=True, dtype={"dataset": str})
    tested = d.kind.str.endswith(" test")
    return d[~tested], d[tested]


def main_run(d):
    """Methods that ran on every study."""
    size = d.groupby("method").size()
    d = d[d.method.isin(size.index[size == size["none"]])]
    s = d[d.kind == "simulated"]
    batchy, null = s[s.effect != "null"], s[s.effect == "null"]
    w, sets = relative(batchy, "seed", "rmse"), by_set(d).groupby("dataset").mean()
    yield tidy("error", "simulated", np.exp(w.mean()), len(w))
    yield tidy("error", "real", np.exp(sets.mean()), len(sets))
    yield tidy("change without a batch effect", "simulated", (null.rmse / null.spread).groupby(null.method).mean(),
               null.seed.nunique())
    z = d[(d.kind == "real") & (d.score == "null")].groupby(["method", "dataset"]).value.mean().unstack()
    yield tidy("change without a batch effect", "real", z.mean(axis=1), z.shape[1])
    info = batchy.drop_duplicates("seed").set_index("seed")
    for name in ("effect", "size", "strength", "link", "hidden"):
        for k, g in w.groupby(info[name]):
            yield tidy(f"simulated error by {name}", k if isinstance(k, str) else f"{k:g}", np.exp(g.mean()), len(g))
    for k, row in sets.iterrows():
        kind = TYPES.get(k) or (bb.DEVELOPMENT | bb.SEALED)[k][0] or "other"
        yield tidy("real error by dataset", k, np.exp(row), 1).assign(type=kind)
    ratio = (sets["shrink"] - sets.combat).to_numpy()
    mean, low, high = interval(ratio)
    yield pd.DataFrame([dict(part="shrink relative to combat", setting="real", method="shrink", value=mean, low=low,
                             high=high, studies=len(ratio))])


def tests(d, tested):
    """False positives and power of a test at 0.05: on uncorrected data, and a t-test after correction."""
    s = pd.concat([tested[tested.kind == "simulated test"], d[d.kind == "simulated"]])
    plain, follows = s[s.effect != "drift"], s[(s.effect == "drift") & (s.order_link == 1)]
    for score in ("false_positives", "power"):
        for link, g in plain.groupby("link"):
            yield tidy(f"{score}, simulated", f"{link:g}", g.groupby("method")[score].mean(), g.seed.nunique())
        yield tidy(f"{score}, simulated", "drift follows the group", follows.groupby("method")[score].mean(),
                   follows.seed.nunique())
    r = pd.concat([tested[tested.kind == "real test"], d[(d.kind == "real") & (d.score == "false_positives")]])
    for k, g in r.groupby("dataset"):
        yield tidy("false_positives, real", k, g.groupby("method").value.mean(), 1)


def some(d):
    """Every method for part of the studies, next to others on the same ones."""
    key = ["kind", "dataset", "donor", "score", "seed"]
    d = d.reindex(columns=list(dict.fromkeys([*d.columns, *key])))
    size = d.groupby("method").size()
    for m in sorted(set(size.index) - set(SEVERAL)):
        ran = d[(d.method == m) & (d.note == "") & ~((d.score == "rsd") & (m in LEARN_FROM_QC))]
        e = d[d.method.isin([m, *SEVERAL])].merge(ran[key], on=key)
        s, z = (e[(e.kind == "simulated") & ((e.effect == "null") == k)] for k in (False, True))
        parts = {"simulated error": relative(s, "seed", "rmse") if len(s) else None}
        if e.score.isin(["effect", "replicate", "rsd"]).any():
            parts["real error"] = by_set(e).groupby("dataset").mean()
        for part, w in parts.items():
            if w is not None and len(w):
                yield tidy(f"{part}, same studies as {m}", "", np.exp(w.dropna(axis=1, how="any").mean()), len(w))
        if len(z):
            yield tidy(f"change without a batch effect, same studies as {m}", "",
                       (z.rmse / z.spread).groupby(z.method).mean(), z.seed.nunique())
        refused = (d.note[d.method == m] != "").sum()
        if refused:
            yield tidy("refused", m, pd.Series({m: refused}), size[m])


def drift(d):
    """'drift' relative to 'shrink' in simulated studies, with a 95% interval, and on the real sets with a run order."""
    p = d[d.method.isin(["none", "shrink", "drift"])]
    s = p[(p.kind == "simulated") & (p.effect != "null")]
    w, slow = relative(s, "seed", "rmse"), s.drop_duplicates("seed").set_index("seed").effect == "drift"
    scores = by_set(p[p.dataset.isin(p[p.method == "drift"].dataset.dropna())])
    scores = scores.drift - scores["shrink"]
    sets, fair = (v.groupby("dataset").mean() for v in (scores, scores[scores.index.get_level_values("score") != "rsd"]))
    ratio = w.drift - w["shrink"]
    parts = {"values drift": ratio[slow], "no drift": ratio[~slow]}
    rows = [dict(zip(("value", "low", "high"), interval(v)), setting=k, studies=len(v)) for k, v in parts.items()]
    rows += [dict(value=np.exp(v), setting=k, studies=1) for k, v in sets.items()]
    rows += [dict(value=np.exp(v.mean()), setting=k, studies=len(v)) for k, v in
             (("real sets", sets), ("real sets, without pooled samples", fair))]
    yield pd.DataFrame(rows).assign(part="drift relative to shrink", method="drift")


def main(folder):
    folder = Path(folder)
    d, tested = read(folder / "deciding.jsonl")
    rows = [*main_run(d), *tests(d, tested), *drift(d)]
    for f in ("deciding-python.jsonl", "deciding-r.jsonl"):
        rows += some(read(folder / f)[0])
    t = pd.concat(rows)[["part", "setting", "type", "method", "value", "low", "high", "studies"]]
    t.round(4).to_csv(OUT, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
