"""Evaluation and frozen-correction benchmarks with explicit eligibility."""
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import t
from .correction import METHODS, fit_correction
from .evaluation import evaluate
from .model import fit_batch
from .simulation import Simulation


def _inputs(data):
    d = data.observed if isinstance(data, Simulation) else data
    return d.analysis(), d.obs


def _split(obs):
    if "test" not in obs or not pd.api.types.is_bool_dtype(obs.test) or obs.test.isna().any():
        raise ValueError("Supply a complete Boolean test split.")
    if obs.test.nunique()!=2:
        raise ValueError("Need both calibration and evaluation samples.")
    if "subject" in obs and obs.groupby("subject").test.nunique().max()>1:
        raise ValueError("Split all visits of a subject together.")
    return obs.test


def _panel(x, train, limit):
    calibration = x.loc[train]
    complete = np.isfinite(calibration).all()
    features = calibration.loc[:, complete].var().sort_values(ascending=False, kind="stable")
    if limit is not None and (not isinstance(limit, int) or limit<1):
        raise ValueError("max_features must be a positive integer.")
    return features[features>0].index[:limit]


def benchmark_evaluation(data, *, protected=(), max_features=None, **options):
    """Score held-out observations. For simulations, compare a batch contrast to paired truth."""
    x, obs = _inputs(data)
    test = _split(obs)
    panel = _panel(x, ~test, max_features)
    y, meta = x.loc[test, panel], obs.loc[test]
    out = evaluate(y, meta, protected=protected, **options)
    if isinstance(data, Simulation) and meta.batch.nunique()==2:
        start = perf_counter()
        row = dict(method="adjusted_contrast", metric="technical_contrast_rmse", status="ok", reason="")
        try:
            cov = meta[list(protected)] if protected else None
            fit = fit_batch(y, meta.batch, cov)
            b, a = fit.offsets.index
            estimate = fit.batch_contrast(b, a).estimate
            tech = y - data.clean.analysis().loc[y.index, panel]
            truth = tech[meta.batch==b].mean()-tech[meta.batch==a].mean()
            row["estimate"] = np.sqrt(((estimate-truth)**2).mean())
        except ValueError as exc:
            row.update(estimate=np.nan, status="ineligible", reason=str(exc))
        out = pd.concat([out, pd.DataFrame([{**row,"seconds":perf_counter()-start}])],ignore_index=True)
    return out.assign(n_train=(~test).sum(), n_test=test.sum(), n_features=len(panel))


def benchmark_correction(data, *, protected=(), methods=METHODS, max_features=None):
    """Fit on calibration rows only. Equal-batch means and descriptive t intervals.

    Validation precision is the RMS feature SD across repeated validation measurements.
    Material contrasts compare the first two sorted groups available within each batch.
    """
    x, obs = _inputs(data)
    test = _split(obs)
    panel = _panel(x, ~test, max_features)
    y = x.loc[:, panel]
    train, hold = obs.loc[~test], obs.loc[test]
    clean = data.clean.analysis().loc[hold.index, panel] if isinstance(data, Simulation) else None
    rows = []
    pairs = sorted(hold.group.unique())[:2] if "group" in hold else []
    for method in methods:
        start = perf_counter()
        try:
            fitted = fit_correction(y.loc[train.index], train, method, protected=protected)
            pred = fitted.transform(y.loc[hold.index], hold)
            seconds = perf_counter()-start
            def add(metric, values):
                v = pd.Series(values, dtype=float).dropna()
                mean = v.mean()
                margin = (t.ppf(.975, len(v)-1)*v.std()/np.sqrt(len(v))
                          if len(v)>1 else np.nan)
                rows.append((method,metric,mean,mean-margin,mean+margin,len(v),seconds,
                             "ok" if len(v) else "ineligible","" if len(v) else "No eligible batch."))
            by = hold.groupby("batch", observed=True, sort=False)
            if clean is not None:
                add("counterfactual_rmse", [np.sqrt(np.mean((pred.loc[g.index].to_numpy()-
                    clean.loc[g.index].to_numpy())**2)) for _, g in by])
            if len(pairs)==2:
                anchor = clean if clean is not None else y
                changes = []
                strata = ["batch", "mRNA_amount"] if "mRNA_amount" in hold else ["batch"]
                contrast_batches = []
                for _, g in hold.groupby(strata, observed=True):
                    i, j = [g.index[g.group==level] for level in pairs]
                    if len(i) and len(j):
                        error = (pred.loc[i].mean()-pred.loc[j].mean())-(anchor.loc[i].mean()-anchor.loc[j].mean())
                        changes.append(np.sqrt(np.mean(error**2)))
                        contrast_batches.append(g.batch.iloc[0])
                add("material_contrast_rmse", pd.Series(changes, index=contrast_batches, dtype=float).groupby(level=0).mean())
            if "group" in hold or ("type" in hold and hold.type.eq("validate").all()):
                labels = hold.group if "group" in hold else pd.Series("validation", index=hold.index)
                # Between-batch disagreement for a common material; a descriptive endpoint.
                if "mRNA_amount" in hold:
                    labels = pd.Series(list(zip(labels, hold.mRNA_amount)), index=hold.index)
                means = pred.groupby([labels, hold.batch], observed=True).mean()
                shared = means.groupby(level=0).filter(lambda g: len(g)>1)
                centered = shared - shared.groupby(level=0).transform("mean")
                v = (centered**2).mean(axis=1).groupby(level=1).mean().pow(.5)
                add("matched_material_batch_rms", v)
            if "type" in hold and hold.type.eq("validate").all():
                add("validation_within_batch_sd", [np.sqrt(pred.loc[g.index].var().mean())
                                                   for _, g in by if len(g)>1])
        except ValueError as exc:
            rows.append((method,None,np.nan,np.nan,np.nan,0,perf_counter()-start,"ineligible",str(exc)))
    return pd.DataFrame(rows, columns=["method","metric","estimate","lower","upper","n_batches",
                        "seconds","status","reason"]).assign(n_train=len(train), n_test=len(hold), n_features=len(panel))

