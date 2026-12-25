"""Advice on corrections for one study. Every rule is a condition with its reason and its evidence."""
import json
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from ._table import COUNT_METHODS, INTEGRATION_METHODS
from .design import CONFOUNDED, check_design
from .model import _marked, fit_batch
from .registry import DATA_TYPES, _shipped

INTEGRATED = ("scrna", "scatac", "spatial")  # Cells whose batches are joined without looking at the sample table.
CELLS = (*INTEGRATED, "cytometry")
BENCHMARK = "deepbatch benchmark on simulated data and 14 public datasets: "
TESTED = ("microarray", "rnaseq", "methylation", "proteomics", "metabolomics", "microbiome")  # Kinds of these datasets.
REPEATS = "deepbatch benchmark, spread of repeated samples in two metabolomics sets: "
GUIDANCE = "Published guidance, not our benchmark: "
TRAN = GUIDANCE + "Tran et al. 2020, Genome Biology, https://doi.org/10.1186/s13059-019-1850-9"
LUECKEN = GUIDANCE + "Luecken et al. 2022, Nature Methods, https://doi.org/10.1038/s41592-021-01336-8"
YU = "Published guidance on RNA, protein and metabolite data, not our benchmark: " + (
    "Yu et al. 2023, Genome Biology, https://doi.org/10.1186/s13059-023-03047-z")
WANG = GUIDANCE + "Wang and Lê Cao 2023, Briefings in Bioinformatics, https://doi.org/10.1093/bib/bbac622"
# A comparison in which ComBat did well, for data that our benchmark does not hold.
COMBAT = {"imaging": GUIDANCE + "Fortin et al. 2018, NeuroImage, https://doi.org/10.1016/j.neuroimage.2017.11.024"}


def _cell_rules(data, s):
    """Methods for cells, best first: name, reason and evidence. None means that a method rests on its own paper."""
    if data == "scrna":
        three = "One of three methods recommended after a comparison of 14 methods."
        atlas = "Did well on complex sets, such as organ atlases, in a comparison of 16 methods."
        yield "harmony", "Fast, and the first method to try after a comparison of 14 methods.", TRAN
        yield "seurat", three, TRAN
        yield "liger", three, TRAN
        yield "scanorama", atlas, LUECKEN
        yield "scvi", atlas, LUECKEN
        yield "mnn", "Among the best on human immune cells in a comparison of 16 methods.", LUECKEN
    elif data == "scatac":
        two = "One of two methods that consistently removed scATAC batch effects in a comparison of 16 methods."
        yield "harmony", two, LUECKEN
        yield "liger", two, LUECKEN
    elif data == "spatial":
        yield "precast", "Uses the position of every spot.", None
    elif data == "cytometry":
        if s.references >= 100:
            yield "cytonorm", "Every batch holds at least 100 cells of the shared control sample.", None
        if s.separable:
            yield "cycombine", "Needs no shared control sample.", None


def _model_rules(data, s):
    """Methods that estimate batch from the study samples themselves."""
    new = "" if data in TESTED else " Your data type is not part of it."
    apart = ", and batch can be separated from the protected covariates." if s.protected else "."
    yield "shrink", "Learns from all features how large the batch effect is" + apart, (
        BENCHMARK + "the lowest average error of the methods that need no QC samples." + new)
    if s.ordered and s.most >= 10:
        yield "drift", "The run order is known, so drift within batches can be removed too, without QC samples.", (
            BENCHMARK + "a lower error than 'shrink' where values drift, and the same elsewhere." + new)
    if data == "microbiome":
        yield "mmuphin", "Allows for the many zeros in microbiome counts.", None
        if not s.numeric:
            yield "plsda_batch", "Sets differences between groups aside before it removes batch.", None
        yield "conqur", "Returns counts that keep their many zeros.", None
        yield "limma", ("Among the best for balanced designs in a comparison on such data, in which ComBat left more "
                        "batch variation than the others."), WANG
        return
    if s.least >= 2:
        yield "combat", "The most used method, and every batch has the two or more samples it needs.", COMBAT.get(
            data, BENCHMARK + "the lowest average error of the established methods that need no QC "
                                    "samples, level with its variant 'recombat'." + new)
    yield "limma", ("A simpler choice when batches differ in level and not in spread." if s.least >= 2 else
                    "Can use a batch with a single sample, which ComBat cannot, but that sample then adds nothing to "
                    "comparisons."), BENCHMARK + "as good as ComBat on the real data, and worse on the simulated data." + new
    if s.least >= 2:
        yield "combat_seq", "Returns whole-number counts, for tools that need them.", None
    if s.controls:
        yield "ruvseq", ("Control genes are known, and some samples were measured more than once." if s.repeats else
                         "Control genes are known."), None
        yield "ruvg", "Features that should not differ between groups are known.", None
    if s.least >= 5:
        yield "beclear", "Changes only genes that differ in a batch, and leaves all other values as measured.", None
    if s.curved:
        yield "neuroharmonize", f"Fits a smooth curve for {', '.join(s.curved)}, where ComBat fits a line.", None
    if s.whole and s.samples >= 8:
        yield "waveica", "Looks for drift at several speeds, from fast to slow.", None


def _bulk_rules(data, s):
    """Methods for whole samples, best first."""
    if s.separable:
        yield from _model_rules(data, s)
    if s.standards:
        if s.enough:
            yield "bmis", "The QC samples show which internal standard suits each feature.", None
        if s.protected and s.separable:
            yield "ccmn", "Protects the named groups when metabolites interfere with the internal standards.", None
        if s.samples >= s.standards + 3:
            yield "nomis", "Combines all internal standards for each feature.", None
        yield "standard_mean", "The simplest use of the internal standards.", None
    if s.references:
        yield "ratio", ("The same reference was measured in every batch." if s.separable else
                        "Batch and biology overlap completely, so only the shared reference can separate them."), (
            REPEATS + "less than without correction, but more than after ComBat."
            if s.separable and data == "metabolomics" else YU)
    if s.bridged:
        yield "ruv3", ("Some samples were measured in more than one batch, and their differences show what to "
                       "remove."), None
    if s.ordered and s.references >= 8 and s.others >= 3:
        yield "serrf", "Every batch has eight or more QC samples, enough to learn drift from related features.", (
            REPEATS + "in the one with enough QC samples, the least of all methods that learn from them.")
    if s.runs >= 4:
        yield "qc_drift", "Every batch has QC samples at four or more places in the run, so drift can be followed.", (
            REPEATS + "less than without correction, but more than after ComBat.")
    if s.ordered and s.least >= 8 and s.design.status == "balanced":
        yield "probatch", "The run order is known, so drift can be learned from all samples, without QC samples.", None


def _facts(obs, batch, protected, reference, order, sample, controls, standards=None):
    """What the rules look at. Counts are those of the batch that has the fewest."""
    b = obs[batch]
    design = check_design(b, obs[protected] if protected else None)
    ref = _marked(obs, reference)
    ref = pd.Series(False, obs.index) if ref is None else ref
    run = obs[order] if order in obs else pd.Series(np.nan, obs.index)
    ordered = is_numeric_dtype(run) and run.notna().all()
    numeric = [p for p in protected if is_numeric_dtype(obs[p]) and not is_bool_dtype(obs[p])]
    met = b.groupby(obs[sample], sort=False).nunique() == b.nunique() if sample in obs else pd.Series(dtype=bool)
    return SimpleNamespace(
        design=design, separable=design.status != "confounded", samples=len(obs), least=design.batch_sizes.min(),
        most=design.batch_sizes.max(),
        references=ref.groupby(b).sum().min(), others=(~ref).groupby(b).sum().min(), ordered=ordered,
        runs=run.where(ref).groupby(b).nunique().min() if ordered else 0, whole=ordered and run.is_unique,
        protected=protected, numeric=numeric, curved=[p for p in numeric if obs[p].nunique() > 10],
        standards=0 if standards is None else len(standards), enough=ref.sum() >= 3,
        controls=controls is not None, repeats=sample in obs and obs[sample].dropna().duplicated().any(),
        bridged=sample in obs and (b.groupby(obs[sample]).nunique() > 1).any(),
        everywhere=[] if met.all() else [str(v) for v in met.index[met]])


def _hints(obs, data, s, reference, order):
    """What a small change to the sample table would make possible."""
    if data in ("metabolomics", "proteomics") and order in obs and not s.ordered:
        yield f"The column '{order}' is not a complete numeric run order, so methods that need one are left out."
    if data == "metabolomics" and s.ordered and not s.whole:
        yield ("The run order holds repeats, so 'waveica' is left out. If the order restarts in every batch, number "
               "the samples through all batches.")
    if s.everywhere and reference not in obs:
        yield (f"Some samples were measured in every batch: {', '.join(s.everywhere[:5])}. Mark them in a True/False "
               f"column named '{reference}' to use them as shared references.")


def _caution(data, m, s):
    """What to watch for in this study, besides what the method list says."""
    if "reference" in m["needs"]:
        return ""
    if data in INTEGRATED:
        if not s.separable:
            return " Batch and biology overlap completely here, so real differences can be removed as well."
        return " The protected covariates are not used, so check that their groups still differ." if s.protected else ""
    if not s.protected:
        return " No protected covariates were named, so biology that is uneven across batches would be removed as well."
    if s.design.status == "partial":
        return " Groups are uneven across batches here, so test them on the original data with batch in the model."
    return ""


def _call(m, batch, protected, columns, sample, repeats):
    """The call that runs a method. Arguments that keep their default are left out."""
    name = m["id"]
    function, given = (("correct_counts", "counts") if name in COUNT_METHODS else
                       ("integrate", "x") if name in INTEGRATION_METHODS else ("correct", "x"))
    given = {"harmony": "embedding", "scvi": "counts", "beclear": "beta"}.get(name, given)
    out = [given, "obs", f'method="{name}"']
    if batch != "batch":
        out.append(f"batch={json.dumps(batch)}")
    if protected and function != "integrate":
        out.append(f"protected={json.dumps(protected)}")
    out += [f"{c}={json.dumps(v)}" for c, v in columns.items() if c in m["needs"] and c != v]
    if name == "ruv3" or name == "ruvseq" and repeats:
        out.append(f"replicates={json.dumps(sample)}")
    if "controls" in m["needs"]:
        out.append("controls=controls")
    if "standards" in m["needs"]:
        out.append("standards=standards")
    return f"{function}({', '.join(out)})"


def suggest_methods(obs, data_type, *, batch="batch", protected=(), reference="reference", order="order",
                    sample="sample", controls=None, standards=None):
    """Suggest corrections that suit a study and can run now from Python, best first.

    obs: one row per sample, or per cell for single-cell, spatial and cytometry data.
    data_type: a name in DATA_TYPES, or 'generic' for any other table.
    protected: covariates to keep, such as the biological group.
    reference: True/False column marking shared reference or QC samples.
    order: run order. sample: column that is equal for repeats of one sample.
    controls: features that should not differ between groups, if any are known.
    standards: names of the internal standards, if there are any.

    'reason' and 'watch_for' explain each method for this study. 'evidence' names
    our own benchmark, or says that the advice rests on published work instead.
    'run_with' is the call to use: x stands for the prepared matrix, embedding
    for `Prepared.embedding`, counts for raw counts and beta for methylation beta
    values. 'package' is what the method needs installed.
    The advice sees the design and not the measurements, so check with `detect`
    that there is a batch effect at all.
    """
    if data_type not in (*DATA_TYPES, "generic"):
        raise ValueError(f"Unknown data type '{data_type}'. Choose from: {', '.join(DATA_TYPES)}, generic.")
    protected = [protected] if isinstance(protected, str) else list(protected)
    named = {batch, *protected, *({reference, order, sample} - {"reference", "order", "sample"})}
    if named - set(obs):
        raise ValueError(f"Columns not found in obs: {', '.join(sorted(named - set(obs)))}.")
    if data_type in INTEGRATED:
        obs = obs[list(dict.fromkeys([batch, *protected]))]
    s = _facts(obs, batch, protected, reference, order, sample, controls, standards)
    cov = obs[protected] if protected else None
    hints = list(_hints(obs, data_type, s, reference, order))
    if data_type in CELLS:
        if s.least <= 30:
            raise ValueError("Methods for cells need one row per cell or spot, with more than 30 in every batch. For "
                             "one row per sample, use 'rnaseq', 'atac' or 'generic'.")
    elif s.separable:
        # Stops with the reason if the linear model behind these methods cannot be fitted.
        fit_batch(pd.DataFrame({"x": np.arange(len(obs))}, obs.index), obs[batch], cov)
    elif not (s.references or s.bridged or s.standards):
        raise ValueError(" ".join([CONFOUNDED, *hints]))
    known, rows, elsewhere = {m["id"]: m for m in _shipped("methods.json")}, [], []
    for name, reason, evidence in (_cell_rules if data_type in CELLS else _bulk_rules)(data_type, s):
        m = known[name]
        if not {"any", data_type} & set(m["data"]):
            continue
        if m["python"]["status"] == "absent":
            elsewhere += [name] * (m["r"]["status"] != "absent")
            continue
        rows.append((name, m["title"], reason, m["avoid_when"] + _caution(data_type, m, s),
                     evidence or f"The method's own paper, not our benchmark: {m['cite']}, https://doi.org/{m['doi']}",
                     _call(m, batch, protected, {"reference": reference, "order": order}, sample, s.repeats),
                     m["python"]["package"] or ""))
    if not rows:
        raise ValueError(" ".join([
            f"No suitable method for {data_type} data with this design runs from Python.",
            f"The R package has: {', '.join(elsewhere)}." if elsewhere else
            f"`list_methods(data='{data_type}')` shows what each method needs.", *hints]))
    for hint in hints:
        warnings.warn(hint, stacklevel=2)
    return pd.DataFrame(rows, columns=["id", "title", "reason", "watch_for", "evidence", "run_with", "package"])
