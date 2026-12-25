"""Self-contained HTML report: design, detection, correction, comparison and methods text."""
from html import escape
from importlib.util import find_spec
from importlib.metadata import PackageNotFoundError, version
import io
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .compare import compare_methods
from ._detection_more import missing_by_batch, outlier_samples
from .detection import detect
from .methods import CORRECT_METHODS, correct
from .model import _marked
from .registry import _papers, _shipped

CSS = """:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f9f9f9;color:#191919;
font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}main{max-width:980px;margin:auto;padding:32px 16px 64px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 8px}p{max-width:70ch}.sub{color:#666}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:20px 0}
.tile,.card{background:#fff;border:1px solid #e7e7e7;border-radius:8px;padding:14px 16px}.tile b{display:block;
font-size:22px;font-weight:600}.tile span{color:#666;font-size:13px}.card{margin:12px 0;overflow-x:auto}
.card svg{max-width:100%;height:auto;display:block}.note{border-left:3px solid #f2a600;background:#fff;padding:8px 14px;
margin:8px 0}table{border-collapse:collapse;font-size:13px;width:100%}th,td{text-align:left;padding:5px 10px;
border-bottom:1px solid #e7e7e7}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}summary{cursor:pointer;
color:#666}@media print{body{background:#fff}.card,.tile{break-inside:avoid}}"""


def _svg(fig):
    import matplotlib
    buffer = io.StringIO()
    with matplotlib.rc_context({"svg.hashsalt": "deepbatch", "svg.fonttype": "path"}):
        fig.savefig(buffer, format="svg", metadata={"Date": None})
    text = buffer.getvalue()
    return text[text.index("<svg"):]


def _prefix(svg, i):
    """Keep ids unique when several figures share one page."""
    return svg.replace('id="', f'id="f{i}-').replace('"#', f'"#f{i}-').replace("url(#", f"url(#f{i}-")


def _table(frame):
    numeric = [pd.api.types.is_numeric_dtype(frame[c]) for c in frame]
    head = "".join(f'<th{" class=n" if n else ""}>{escape(str(c))}</th>' for c, n in zip(frame, numeric))
    body = "".join("<tr>" + "".join(
        f'<td{" class=n" if n else ""}>{escape(("" if pd.isna(v) else f"{v:.4g}") if n else str(v))}</td>'
        for v, n in zip(row, numeric)) + "</tr>" for row in frame.itertuples(index=False))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _references(ids):
    """The papers behind the given methods, as a list with links."""
    items = [(escape(p["text"].removesuffix(f"https://doi.org/{doi}")), escape(f"https://doi.org/{doi}"))
             for doi, p in _papers(ids).items()]
    return "<ol>" + "".join(f'<li>{text}<a href="{url}">{url}</a></li>' for text, url in items) + "</ol>"


def report(data, obs, path, *, batch="batch", protected=(), method="auto", reference="reference", order="order",
           title="Batch effect report", permutations=999, seed=0, steps=(), raw=None, **options):
    """Detect, correct, compare and write one HTML file. Returns the CorrectionResult.

    steps: preparation notes to print, such as Prepared.steps.
    raw: optional measured values before imputation, for a map of missing values. Zeros that mean missing must be NaN.
    options: settings of the correction method, as in `correct`.
    """
    protected = [protected] if isinstance(protected, str) else list(protected)
    obs = obs.loc[data.index]
    found = detect(data, obs, batch=batch, protected=protected, permutations=permutations, seed=seed)
    b = obs[batch]
    messages = list(found.design.messages)
    result, scores = None, None
    if not callable(method) and "seed" in (CORRECT_METHODS.options(method) if method in CORRECT_METHODS else ()):
        options = {"seed": seed, **options}
    try:
        result = correct(data, obs, method=method, batch=batch, protected=protected, reference=reference, order=order,
                         **options)
        messages += [m for m in result.warnings if m not in messages]
    except ValueError as exc:
        messages.append(f"No correction was applied. {exc}")
    try:
        scores = compare_methods(data, obs, batch=batch, protected=protected, reference=reference, seed=seed)
    except ValueError as exc:
        messages.append(f"Method comparison skipped. {exc}")
    try:
        odd = outlier_samples(data, obs, batch=batch, protected=protected)
        if odd.unusual.any():
            names = [f"{i} ({r})" for i, r in odd.reason[odd.unusual].items()]
            messages.append(f"Unusual within their batch: {', '.join(names[:10])}" +
                            (f" and {len(names) - 10} more" if len(names) > 10 else "") +
                            ". Check these samples before correcting; they are still included here.")
    except ValueError:
        pass  # Batches are too small, or a protected covariate is continuous.
    after = result.matrix if result is not None else None
    value = found.table.set_index(["method", "metric"]).value
    figures = []

    def add(heading, text, make):
        try:
            figures.append((heading, text, _svg(make())))
        except (ValueError, np.linalg.LinAlgError) as exc:
            messages.append(f"Figure '{heading}' skipped. {exc}")

    for name in protected:
        if obs[name].nunique() <= 20:
            add(f"Study design: {name}", "Empty cells mean that batch and group overlap completely there, which "
                "limits what any correction can do.", lambda name=name: plots.plot_confounding(obs, batch, name))
    add("Main patterns", "Samples that group by batch before correction, and mix after it, point to a batch effect "
        "that was reduced.", lambda: plots.plot_pca(data, b, after, title=batch))
    for name in protected:
        if obs[name].nunique() <= 8:
            add(f"Main patterns by {name}", "Biological groups should stay as distinct after correction as before.",
                lambda name=name: plots.plot_pca(data, obs[name], after, title=name))
    few = [p for p in protected if obs[p].nunique() <= 20]
    add("What explains the variation", "Each factor is taken alone, so shares can overlap.",
        lambda: plots.plot_variance(data, obs, batch, few, after))
    if raw is not None and raw.loc[data.index].isna().to_numpy().any():
        gaps = missing_by_batch(raw.loc[data.index], obs, batch=batch, permutations=min(permutations, 199), seed=seed)
        if gaps.overall.p_value < 0.05:
            messages.append(f"Values are missing more often in some batches (permutation p = {gaps.overall.p_value:.3g}). "
                            "Imputation can turn this into a batch effect.")
        add("Missing values", "Features that are missing mostly in one batch can look like a batch effect after "
            "imputation.", lambda: plots.plot_missing(raw.loc[data.index], obs, batch))
    add("Sample distributions", "Bars show the middle half of each sample's values; thin lines cover 10% to 90%.",
        lambda: plots.plot_rle(data, b, after))
    add("Value distributions", "Curves that differ between batches suggest shifts in level or spread.",
        lambda: plots.plot_density(data, b, after))
    add("Level and spread of each batch", "The same values, batch by batch. After correction, medians should sit near the "
        "dashed line and shapes should look alike.", lambda: plots.plot_violin(data, b, after, title=batch))
    add("Sample correlation", "Blocks along the diagonal show samples resembling their own batch.",
        lambda: plots.plot_correlation(data, b, after))
    if len(data) <= 120:
        add("Sample clustering", "Branches made of one batch show samples resembling their own batch.",
            lambda: plots.plot_dendrogram(data, b, after, title=batch))
    if len(data) >= 200 and find_spec("umap"):
        add("Map of the samples", "Groups that hold a single batch before correction should mix after it.",
            lambda: plots.plot_embedding(data, b, after, title=batch, seed=seed))
    add("Mean and spread", "Curves that differ between batches mean that batch also changes the spread.",
        lambda: plots.plot_mean_variance(data, b, after))
    if "feature_f" in found.features.columns.get_level_values(0):
        add("Features affected", "A peak near zero means that many features differ between batches.",
            lambda: plots.plot_pvalues(found.features["feature_f"]))
    add("Most affected features", "Samples are grouped by batch. Colours that change at the white lines before "
        "correction, and no longer do after it, show a reduced batch effect.",
        lambda: plots.plot_heatmap(data, obs, batch, few, after, features=30))
    add("Closest look", "The features most affected by batch, before and after correction.",
        lambda: plots.plot_features(data, obs, batch, after=after, protected=protected,
                                    by=few[0] if few and obs[few[0]].nunique() <= 8 else None))
    for name in few if after is not None else []:
        if 2 <= obs[name].nunique() and (obs[name].nunique() <= 10 or not pd.api.types.is_numeric_dtype(obs[name])):
            add(f"Group differences: {name}", "One point per feature, for the two largest groups. If correction kept the "
                "biology, points in the right panel lie on the line.",
                lambda name=name: plots.plot_contrast(data, obs, batch, name, after, protected=protected))
    timed = order in obs and pd.api.types.is_numeric_dtype(obs[order])
    shared = _marked(obs, reference)
    refs = 0 if shared is None else int(shared.sum())
    if timed and refs >= 5:
        add("Control chart", "Shared reference samples should stay near the centre line. Steps between batches or "
            "slopes within them are technical.",
            lambda: plots.plot_control_chart(data, obs, after=after, order=order, batch=batch, reference=reference))
    if timed and refs >= 4:
        add("Run order", "The feature most affected by batch, in the order samples were run.",
            lambda: plots.plot_drift(data, obs, after=after, order=order, batch=batch, reference=reference))
    elif timed and result is not None and "feature_f" in found.features:
        top = found.features["feature_f"].partial_r2.idxmax()
        add("Run order", "The feature most affected by batch, in the order samples were run.",
            lambda: plots.plot_run_order(data, obs, top, order=order, batch=batch, reference=reference))
    if scores is not None:
        add("Method comparison", "Each method was estimated on half of the samples and scored on the other half. "
            "Small differences between methods are not meaningful.", lambda: plots.plot_scorecard(scores))
        if scores.biology_kept.notna().any():
            add("Batch removal against biology", "A good method removes batch without losing biology.",
                lambda: plots.plot_tradeoff(scores))

    about = "" if result is None else "User-supplied function" if callable(method) else CORRECT_METHODS[result.method]
    p = value.get(("adaptive", "omnibus_p"), np.nan)
    verdict = "Not tested" if not np.isfinite(p) else "Detected" if p < 0.05 else "Not detected"
    share = value.get(("variance", "adjusted_batch_share_remaining"), np.nan)
    hit = value.get(("feature_f", "features_below_q05"), np.nan)
    tiles = [("Batch effect", verdict, f"permutation p = {p:.3g}" if np.isfinite(p) else "see the notes"),
             ("Variation due to batch", f"{max(share, 0):.1%}" if np.isfinite(share) else "n/a",
              "after accounting for biology" if protected else "of the total"),
             ("Features affected", f"{hit:.0%}" if np.isfinite(hit) else "n/a", "BH q below 0.05"),
             ("Study design", found.design.status.capitalize(), f"{b.nunique()} batches, {len(b)} samples"),
             ("Correction", result.method if result else "None", about)]
    try:
        ver = version("deepbatch")
    except PackageNotFoundError:
        ver = "development"
    known = {m["id"]: m for m in _shipped("methods.json")}
    cited = {i: m["cite"].split(",")[0] for i, m in known.items() if m["doi"]}

    def named(ids):
        return "; ".join(known[i]["title"] + (f" ({cited[i]})" if i in cited else "") for i in ids)

    tested = list(found.table.method[found.table.status != "ineligible"].unique())
    used = [] if result is None or callable(method) else [result.method]
    compared = [] if scores is None else [i for i in known if i in scores.index[scores.batch_left.notna()]]
    methods = [f"Batch effects were assessed with deepbatch {ver} on {data.shape[0]} samples, {data.shape[1]} features "
               f"and {b.nunique()} batches" + (f", protecting {', '.join(protected)}." if protected else "."),
               f"Detection methods: {named(tested)}."]
    if {"adaptive", "dispersion"} & set(tested):
        methods.append(f"The permutation tests used {permutations} permutations" +
                       (" within strata of the protected covariates" if protected else "") + f" (seed {seed}).")
    methods.append("No correction was applied." if result is None else f"Data were corrected with '{result.method}' "
                   f"({'; '.join([about] + [cited[i] for i in used if i in cited])}). {result.reason}")
    if compared:
        methods.append(f"Corrections compared on samples not used to estimate them: {named(compared)}.")
    parts = [f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport "
             f"content='width=device-width,initial-scale=1'><title>{escape(title)}</title><style>{CSS}</style></head>"
             f"<body><main><h1>{escape(title)}</h1><p class=sub>{data.shape[0]} samples, {data.shape[1]} features</p>",
             "<div class=tiles>" + "".join(f"<div class=tile><span>{escape(a)}</span><b>{escape(v)}</b>"
                                           f"<span>{escape(c)}</span></div>" for a, v, c in tiles) + "</div>"]
    parts += [f"<div class=note>{escape(m)}</div>" for m in messages]
    if len(steps):
        parts.append("<h2>Data preparation</h2><ol>" + "".join(f"<li>{escape(s)}</li>" for s in steps) + "</ol>")
    for i, (heading, text, svg) in enumerate(figures):
        parts.append(f"<h2>{escape(heading)}</h2><p>{escape(text)}</p><div class=card role=img "
                     f"aria-label='{escape(heading, quote=True)}'>{_prefix(svg, i)}</div>")
    if scores is not None:
        parts.append("<details class=card><summary>Method comparison values</summary>" +
                     _table(scores.reset_index()) + "</details>")
    parts.append("<details class=card><summary>All detection results</summary>" +
                 _table(found.table.fillna({"metric": ""})) + "</details>")
    parts.append(f"<h2>Using the corrected data</h2><p>Corrected values suit plots, clustering and prediction. For "
                 f"differential testing, use the original data and include batch in the model, as test_groups does.</p>"
                 f"<h2>Methods text</h2><p>{escape(' '.join(methods))}</p>"
                 f"<h2>References</h2>{_references([*tested, *used, *compared])}</main></body></html>")
    Path(path).write_text("".join(parts), encoding="utf-8")
    return result
