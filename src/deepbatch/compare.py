"""Compare corrections on samples that were not used to estimate them."""
import numpy as np
import pandas as pd

from .correction import fit_correction
from ._shrinkage import _shrink
from .design import check_design
from .model import _labels, _marked, fit_batch

COMPARABLE = ("none", "limma", "shrink", "combat", "ratio")


def _fit_apply(method, train, meta, test, meta_test, protected):
    if method == "none":
        return test
    if method == "limma":
        return fit_batch(train, meta.batch, meta[protected] if protected else None).correct(test, meta_test.batch)
    if method == "shrink":
        return _shrink(train, meta.batch, meta[protected] if protected else None,
                       (test, meta_test.batch, meta_test[protected] if protected else None))
    name = "reference" if method == "ratio" else method
    return fit_correction(train, meta, name, protected=protected if method == "combat" else ()).transform(
        test, meta_test)


def _shares(data, batch, group):
    """Adjusted share of variation for batch given group, and for group given batch."""
    b = fit_batch(data, batch, group).global_scores.adjusted_batch_share_remaining
    if group is None:
        return b, np.nan
    joint = pd.Series(list(group.itertuples(index=False, name=None)), index=group.index).map(str)
    return b, fit_batch(data, joint, batch.to_frame("batch").astype(str)).global_scores.adjusted_batch_share_remaining


def compare_methods(data, obs, *, batch="batch", protected=(), reference="reference", methods=COMPARABLE,
                    repeats=5, seed=0):
    """Split-half comparison: estimate each correction on one half, score it on the other.

    batch_left is the adjusted share of variation batch still explains (0 is
    ideal). biology_kept is the same quantity for the protected groups. Scoring
    held-out samples matters: in-sample, a linear correction always looks perfect.
    """
    protected = [protected] if isinstance(protected, str) else list(protected)
    meta = obs.loc[data.index, protected].copy()
    meta["batch"] = _labels(obs[batch], data.index)
    shared = _marked(obs, reference)
    if shared is not None:
        meta["reference"] = shared
    if check_design(meta.batch, meta[protected] if protected else None).status == "confounded":
        raise ValueError("Methods cannot be compared when batch and biology are fully confounded.")
    keys = [meta.batch, *[meta[p] for p in protected if meta[p].nunique() <= 10]]
    rng = np.random.default_rng(seed)
    records = []
    for r in range(repeats):
        rank = pd.Series(rng.random(len(meta)), index=meta.index).groupby(
            [k.to_numpy() for k in keys]).rank(method="first")
        half = ((rank + r) % 2 == 0).to_numpy()
        for train in (half, ~half):
            for m in methods:
                try:
                    out = _fit_apply(m, data[train], meta[train], data[~train], meta[~train], protected)
                    b, g = _shares(out, meta.batch[~train], meta.loc[~train, protected] if protected else None)
                    records.append((m, b, g, ""))
                except ValueError as exc:
                    records.append((m, np.nan, np.nan, str(exc)))
    raw = pd.DataFrame(records, columns=["method", "batch_left", "biology_kept", "note"])
    table = raw.groupby("method", sort=False)[["batch_left", "biology_kept"]].mean()
    table["note"] = raw.groupby("method", sort=False).note.agg(lambda n: next((v for v in n if v), ""))
    left = table.batch_left.clip(lower=0).round(4)
    score = left - table.biology_kept.fillna(0).round(4)
    table["rank"] = score.rank(method="min")
    return table.sort_values("rank")


def _long(results, lower=()):
    """A benchmark as one row per method, criterion and dataset."""
    if not {"method", "criterion", "value"} <= set(results):
        wide = results.select_dtypes("number").drop(columns="rank", errors="ignore")
        if "method" in results:
            wide = wide.set_axis(results["method"], axis=0)
        if wide.empty:
            raise ValueError("Supply the columns method, criterion and value, or a table with methods in rows and "
                             "criteria in columns.")
        results = wide.rename_axis("method").reset_index().melt("method", var_name="criterion")
    t = results.assign(dataset=results["dataset"] if "dataset" in results else "all")
    unknown = {lower} if isinstance(lower, str) else set(lower)
    unknown -= set(t.criterion)
    if unknown:
        raise ValueError(f"Not a criterion of these results: {', '.join(map(str, unknown))}.")
    return t.groupby(["method", "criterion", "dataset"], sort=False, observed=True).value.mean().reset_index()


def rank_scores(results, *, lower=()):
    """Accuracy score of every method (rows) in every dataset (columns), from 0 to 1.

    For each dataset and criterion, the methods are ranked and the rank is divided by the number of methods, so that
    the best has 1. The score is the mean over the criteria (Li et al. 2022, doi:10.1038/s41592-022-01480-9).
    Methods without a value get no rank, and methods that failed on a dataset have a gap there.
    results: one row per method, criterion and dataset, with the columns 'method', 'criterion', 'value' and 'dataset',
    or a table with methods in rows and criteria in columns. lower: criteria for which lower values are better.
    """
    t = _long(results, lower)
    lower = [lower] if isinstance(lower, str) else list(lower)
    good = t.value.where(~t.criterion.isin(lower), -t.value)
    by = good.groupby([t.dataset, t.criterion], sort=False)
    t = t.assign(score=by.rank() / by.transform("count"))
    out = t.groupby(["method", "dataset"], sort=False).score.mean().unstack()
    return out.loc[pd.unique(t.method), pd.unique(t.dataset)].rename_axis(index=None, columns=None)
