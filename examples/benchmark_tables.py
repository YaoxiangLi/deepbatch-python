"""Turn raw benchmark results into the small tables that docs/build.py draws.

Usage: python benchmark_tables.py RAW_FOLDER CELLS_FOLDER
RAW_FOLDER holds decision.jsonl and extra.jsonl (correction_benchmark.py), detection.csv and helpers.csv.
CELLS_FOLDER holds the folders of cell_benchmark.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DESIGN = ["scale", "batches", "subjects_per_batch", "confounding"]


def relative(d, key, value):
    """Geometric mean building block: log error over the error without correction."""
    w = np.log(d.pivot(index=key, columns="method", values=value).astype(float).clip(lower=1e-12))
    return w.sub(w["none"], axis=0)


def correction(raw):
    d = pd.read_json(raw / "decision.jsonl", lines=True)
    s = d[(d.kind == "simulated") & (d.features == 200)]
    key = ["scale", "effect", "strength", "batches", "subjects_per_batch", "confounding", "seed"]
    general = ["none", "limma", "combat", "shrink", "center_mean", "center_median", "zscore", "quantile", "eigenms", "sva"]
    w = relative(s[(s.effect != "null") & s.method.isin(general)], key, "rmse").dropna()
    rows = [pd.DataFrame({"part": f"error by {c}", "setting": k, "method": g.columns, "value": np.exp(g.mean()).to_numpy(),
                          "datasets": len(g)}) for c in ("strength", "batches", "subjects_per_batch", "confounding")
            for k, g in w.groupby(level=c)]
    t = d[(d.kind == "simulated") & (d.batches == 4) & (d.subjects_per_batch == 32) & (d.confounding == 0) & (d.note == "")
          & (d.effect == "dense") & (d.scale == "continuous") & (d.strength == 1)]
    t = t.groupby(["method", "features"]).seconds.median().reset_index()
    rows.append(t.assign(part="seconds", setting=t.features.astype(int), value=t.seconds, datasets="")[
        ["part", "setting", "method", "value", "datasets"]])
    e = pd.read_json(raw / "extra.jsonl", lines=True)
    e = e[e.method.isin([*general, "conqur"]) & (e.note == "")]
    x = relative(e[e.score != "null"], ["dataset", "score", "seed"], "value").groupby(["dataset", "score"]).mean()
    x = np.exp(x).stack().rename("value").reset_index()
    rows.append(x.assign(part="added later, relative error", setting=x.dataset + " " + x.score, datasets=1)[
        ["part", "setting", "method", "value", "datasets"]])
    n = e[e.score == "null"].groupby(["dataset", "method"]).value.mean().reset_index()
    rows.append(n.assign(part="added later, change without a batch effect", setting=n.dataset, datasets=1)[
        ["part", "setting", "method", "value", "datasets"]])
    return pd.concat(rows).round(4)


def separation(g, null):
    """Chance that the method's number is higher with a batch effect than without, in the same design."""
    parts = []
    for k, v in g.groupby(DESIGN):
        a, b = v.value.dropna().to_numpy(), null.get(k, np.array([]))
        if len(a) and len(b):
            parts.append(np.mean((a[:, None] > b) + 0.5 * (a[:, None] == b)))
    return np.mean(parts) if parts else np.nan


def detection(raw):
    d = pd.read_csv(raw / "detection.csv", keep_default_na=False, na_values={c: [""] for c in ("method", "value", "alarm", "size",
                    "confounding", "batches", "subjects_per_batch")})
    d = d[d.method.notna()]
    s, r = d[d.kind == "simulated"], d[d.kind == "real"]
    rows = []
    add = lambda part, setting, m, v, n: rows.append(dict(part=part, setting=setting, method=m, value=v, datasets=n))
    for m, g in s.groupby("method"):
        null = g[g.effect == "null"]
        for c, name in ((0.0, "balanced"), (0.5, "related to group")):
            v = null[null.confounding == c].alarm.dropna()
            add("false alarms, simulated", name, m, v.mean(), len(v))
        by = {k: v.value.dropna().to_numpy() for k, v in null.groupby(DESIGN)}
        for e, h in g[g.effect != "null"].groupby("effect"):
            add("power, simulated", e, m, h.alarm.mean(), len(h))
            add("separation, simulated", e, m, separation(h, by), len(h))
        for k, h in g[g.effect.isin(["sparse", "dense", "random"])].groupby("strength"):
            add("power by strength", k, m, h.alarm.mean(), len(h))
    for (m, e), g in r.groupby(["method", "effect"]):
        for k, h in g.groupby("dataset"):
            add("false alarms, real" if e == "null" else "power, real", k, m, h.alarm.mean(), int(h.alarm.notna().sum()))
        for k, h in g.groupby("size"):
            add(("false alarms" if e == "null" else "power") + ", real, by samples per batch", int(k), m, h.groupby("dataset").alarm.mean().mean(),
                h.dataset.nunique())
    t = pd.DataFrame(rows)
    return t[t.value.notna()].round(4)


def helpers(raw):
    d = pd.read_csv(raw / "helpers.csv", keep_default_na=False)
    rows = []
    for v in ("rmse", "effect_rmse"):
        w = relative(d, ["scale", "kind", "strength", "batches", "confounding", "seed"], v)
        for (scale, kind), g in w.groupby(level=["scale", "kind"]):
            m = np.exp(g.mean()).dropna()
            rows.append(pd.DataFrame({"scale": scale, "unwanted": kind, "score": v, "method": m.index, "value": m.to_numpy(),
                                      "datasets": len(g)}))
    return pd.concat(rows).round(4)


def cells(folder):
    rows = []
    for f in sorted(folder.glob("*/scores.csv")):
        rows.append(pd.read_csv(f).assign(dataset=f.parent.name))
        for j in sorted(f.parent.glob("out/*.json")):
            rows.append(pd.DataFrame([dict(method=j.stem, metric="seconds", value=json.loads(j.read_text())["seconds"],
                                           type="Time", dataset=f.parent.name)]))
    return pd.concat(rows).round(4)


if __name__ == "__main__":
    raw, folder = Path(sys.argv[1]), Path(sys.argv[2])
    correction(raw).to_csv(HERE / "correction_benchmark_more.csv", index=False)
    detection(raw).to_csv(HERE / "detection_benchmark_results.csv", index=False)
    helpers(raw).to_csv(HERE / "helper_benchmark_results.csv", index=False)
    cells(folder).to_csv(HERE / "cell_benchmark_results.csv", index=False)
