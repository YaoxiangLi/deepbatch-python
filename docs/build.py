"""Build the guides: `python docs/build.py [methods] [choosing] [benchmark] [tutorial names]`, or everything.

Tutorials are Python scripts. Text stands in comments after `# %%`, and the code between is run. What it prints and the
figures it ends with are placed below it.
"""

import ast
import contextlib
import io
from pathlib import Path
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

import deepbatch as db
from deepbatch import plots
from deepbatch.registry import _shipped

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
HERE = Path(__file__).parent
INK, SOFT, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


def tutorial(name):
    out, space = [], {}
    figure = 0
    for part in (HERE / "tutorials" / f"{name}.py").read_text().split("# %%\n")[1:]:
        lines = part.strip("\n").split("\n")
        n = next((i for i, v in enumerate(lines) if not v.startswith("#")), len(lines))
        out.append("\n".join(v[2:] for v in lines[:n]))
        code = "\n".join(lines[n:]).strip("\n")
        if not code:
            continue
        out.append(f"```python\n{code}\n```")
        body, said = ast.parse(code).body, io.StringIO()
        with contextlib.redirect_stdout(said), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            last = body.pop() if isinstance(body[-1], ast.Expr) else None
            exec(compile(ast.Module(body, []), name, "exec"), space)
            value = eval(compile(ast.Expression(last.value), name, "eval"), space) if last else None
        if hasattr(value, "savefig"):
            figure += 1
            value.savefig(HERE / "figures" / f"{name}{figure}.png", dpi=110)
            out.append(f"![{lines[0][2:].strip('# ')}](../figures/{name}{figure}.png)")
        elif value is not None:
            print(value, file=said)
        if said.getvalue():
            out.append("```\n" + said.getvalue().rstrip() + "\n```")
    (HERE / "tutorials" / f"{name}.md").write_text("\n\n".join(out) + "\n")


NEEDS = {
    "batch": "batch labels",
    "reference": "a shared reference or QC sample in every batch",
    "order": "the run order",
    "protected": "the biology to keep",
    "controls": "features that should not differ between groups",
    "replicates": "repeats of the same sample",
    "standards": "internal standards",
    "subject": "subject labels",
    "group": "group labels",
    "embedding": "an embedding of the cells",
    "celltype": "cell type labels",
    "qc": "repeated QC samples",
}
OWN = {
    "bbknn": ("batch_balanced_neighbors(embedding, obs)", None),
    "scib": ("single_cell_evaluation(adata, ...)", None),
    "qc_metrics": ("qc_metrics(qc_samples, study_samples)", "qcMetrics(x, samples)"),
    "missing_by_batch": ("missing_by_batch(raw, obs)", "missingByBatch(raw, samples)"),
    "outlier_samples": ("outlier_samples(x, obs)", "outlierSamples(x, samples)"),
    "count_batch_tests": ("count_batch_tests(counts, obs)", "countBatchTests(counts, samples)"),
}


def _calls(m):
    from deepbatch._table import COUNT_METHODS, INTEGRATION_METHODS

    i = m["id"]
    more = "".join(f", {k}={k}" for k in ("controls", "standards") if k in m["needs"])
    if i in OWN:
        py, r = OWN[i]
    elif m["task"] == "detect":
        py, r = f'detect(x, obs, methods="{i}")', f'detectBatch(x, samples, methods = "{i}")'
        if m["python"]["status"] == "wrapper":
            py = f'r_evaluation(x, obs.batch, method="{i}")'
    elif i in COUNT_METHODS or i in ("conqur", "combat_seq", "ruvseq"):
        py, r = f'correct_counts(counts, obs, method="{i}"{more})', f'correctCounts(counts, samples, "{i}"{more})'
    elif i in INTEGRATION_METHODS:
        py, r = (
            f'integrate({"counts" if i in ("scvi", "scanvi", "liger") else "embedding"}, obs, method="{i}")',
            f'integrateCells(cells, method = "{i}")',
        )
    else:
        py, r = f'correct(x, obs, method="{i}"{more})', f'correctBatch(x, samples, "{i}"{more})'
    return (
        f"db.{py}" if py and m["python"]["status"] != "absent" else None,
        r.replace("controls=", "controls = ").replace("standards=", "standards = ")
        if r and m["r"]["status"] != "absent"
        else None,
    )


def methods():
    papers, listed, options = (
        _shipped("references.json"),
        _shipped("methods.json"),
        db.list_methods().set_index("id").options,
    )
    folder = HERE / "methods"
    index = [
        "# Methods",
        "",
        "Every method has its own page. *native* means that the package holds the code, *package* that "
        "it calls the named package, and a dash that the method does not run there.",
    ]
    names = {"detect": "Find batch effects", "correct": "Remove batch effects"}
    for task, title in names.items():
        index += ["", f"## {title}", "", "| Method | Python | R | When |", "|---|---|---|---|"]
        for m in (m for m in listed if m["task"] == task):
            here = [
                "native"
                if m[k]["status"] == "native"
                else "–"
                if m[k]["status"] == "absent"
                else m[k]["package"] or "package"
                for k in ("python", "r")
            ]
            index.append(
                f"| [{m['title']}]({m['id']}.md) | {here[0]} | {here[1]} | {m['use_when'].removeprefix('Suits ')} |"
            )
            py, r = _calls(m)
            page = [
                f"# {m['title']}",
                "",
                f"{m['use_when']} {m['avoid_when']}",
                "",
                f"- **Id:** `{m['id']}`",
                f"- **Data:** {', '.join(m['data'])}",
            ]
            if m["needs"]:
                page.append(f"- **Needs:** {', '.join(NEEDS.get(n, n) for n in m['needs'])}")
            page += [f"- **Python:** {here[0]}", f"- **R:** {here[1]}"]
            if options.get(m["id"]):
                page.append(f"- **Python settings and defaults:** {options[m['id']]}")
            if m["licence"]:
                page.append(f"- **Licence of the package behind it:** {m['licence']}")
            page.append("")
            if m["note"]:
                page += [m["note"], ""]
            if py:
                page += ["```python", "import deepbatch as db", py, "```", ""]
            if r:
                page += ["```r", "library(deepbatch)", r, "```", ""]
            page += [
                "## Reference",
                "",
                papers[m["doi"]]["text"]
                if m["doi"]
                else "Part of deepbatch itself."
                if m["cite"] == "deepbatch"
                else "Standard practice, without a paper to cite.",
                "",
                "[All methods](README.md)",
            ]
            (folder / f"{m['id']}.md").write_text("\n".join(page) + "\n")
    (folder / "README.md").write_text("\n".join(index) + "\n")


def choosing():
    """The decision figure for bulk data: questions in blue, answers in orange."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.6, 7.2), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 75))
    ax.axis("off")

    def box(x, y, w, text, answer=False):
        ax.add_patch(
            matplotlib.patches.FancyBboxPatch(
                (x - w / 2, y - 3.6),
                w,
                7.2,
                boxstyle="round,pad=0,rounding_size=1.2",
                facecolor="#fdeee6" if answer else "#e6f1fd",
                edgecolor=ORANGE if answer else BLUE,
                linewidth=1,
            )
        )
        ax.text(x, y, text, ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.35)

    def arrow(a, b, text="", dx=1, dy=0):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=SOFT, linewidth=1, shrinkA=0, shrinkB=0))
        ax.text(
            (a[0] + b[0]) / 2 + dx,
            (a[1] + b[1]) / 2 + dy,
            text,
            fontsize=8.4,
            color=SOFT,
            va="center",
            ha="left" if dx >= 0 else "right",
        )

    box(26, 70, 40, "Is every group present in\nmore than one batch?")
    box(76, 70, 38, "Is the same reference, or are the same\nsamples, measured in every batch?")
    arrow((46, 70), (57, 70), "no", dx=-1, dy=1.6)
    box(62, 56, 24, "ratio, ruv3", True)
    box(87, 56, 22, "No method can help.\nRepeat some samples.", True)
    arrow((68, 66.4), (62, 59.6), "yes", dx=-1.5)
    arrow((84, 66.4), (87, 59.6), "no", dx=1)
    box(26, 55, 40, "Do values drift within a batch, and are\nthere QC samples along the run?")
    arrow((26, 66.4), (26, 58.6), "yes")
    box(76, 42, 38, "qc_drift, qc_spline, serrf\nthen check that no batch effect is left", True)
    arrow((46, 53), (57, 44.5), "yes", dx=-1, dy=-1.8)
    box(26, 40, 40, "Are there internal standards?")
    arrow((26, 51.4), (26, 43.6), "no")
    box(76, 30, 38, "bmis, nomis, ccmn", True)
    arrow((46, 38.5), (57, 31.5), "yes", dx=-1, dy=-1.8)
    box(26, 25, 40, "Is the run order known, and do\nvalues drift along it?")
    arrow((26, 36.4), (26, 28.6), "no")
    box(76, 18, 38, "drift", True)
    arrow((46, 23.5), (57, 19.5), "yes", dx=-1, dy=-1.8)
    box(26, 9, 40, "shrink, the default", True)
    arrow((26, 21.4), (26, 12.6), "no")
    ax.text(
        57,
        7.5,
        "For raw counts, ask for combat_seq or ruvseq.\nFor single cells, use harmony and the other\nintegration "
        "methods.",
        fontsize=8.6,
        color=SOFT,
        va="center",
        linespacing=1.4,
    )
    fig.savefig(HERE / "figures" / "choosing.png", dpi=130)


FAMILIES = {
    "Linear models": ["limma", "combat", "shrink", "recombat"],
    "Centring and scaling": ["center_mean", "center_median", "zscore", "quantile"],
    "Hidden factors": ["eigenms", "sva"],
    "None": ["none"],
}
CELL_NAMES = {
    "none": "no integration",
    "seurat_cca": "seurat (CCA)",
    "seurat_rpca": "seurat (RPCA)",
    "liger_r": "liger",
    "scanvi": "scanvi (told cell types)",
}
CELL_SETS = {"pancreas": "Pancreas, 9 techniques", "immune": "Immune cells, 10 batches", "atac": "Mouse brain ATAC, 3 labs"}


def results(name):
    return pd.read_csv(HERE.parent / "benchmarks" / name)


def keep(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bare(ax, grid="x"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(length=0, labelsize=8.5, labelcolor=INK)
    ax.grid(axis=grid, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def heading(ax, title, sub=""):
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK, pad=20 if sub else 8)
    if sub:
        ax.annotate(sub, (0, 1), xytext=(0, 6), xycoords="axes fraction", textcoords="offset points", fontsize=8, color=SOFT)


def table(ax, t, low, high, title, sub="", form="{:.2f}", dark_is_low=False):
    """A coloured table with the values written in it. Missing results stay white."""
    colours = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#8dbcf0", BLUE, "#123e70"])
    v = t.to_numpy(float)
    shade = np.clip((v - low) / (high - low), 0, 1)
    shade = 1 - shade if dark_is_low else shade
    for (i, k), x in np.ndenumerate(v):
        if np.isnan(x):
            ax.text(k, i, "–", ha="center", va="center", fontsize=8, color=SOFT)
            continue
        ax.add_patch(matplotlib.patches.Rectangle((k - 0.48, i - 0.46), 0.96, 0.92, facecolor=colours(shade[i, k]), linewidth=0))
        ax.text(k, i, form.format(x), ha="center", va="center", fontsize=8, color="white" if shade[i, k] > 0.55 else INK)
    ax.set_xlim(-0.5, v.shape[1] - 0.5)
    ax.set_ylim(len(v) - 0.5, -0.5)
    ax.set_xticks(range(v.shape[1]), t.columns, fontsize=8.5)
    ax.set_yticks(range(len(v)), t.index, fontsize=8.5)
    ax.tick_params(length=0, colors=INK)
    ax.spines[:].set_visible(False)
    heading(ax, title, sub)


def benchmark():
    corrections()
    detections()
    helpers()
    cells()


KINDS = {"microarray": "microarray", "rnaseq": "RNA-seq", "methylation": "methylation", "proteomics": "proteomics",
         "metabolomics": "metabolomics", "microbiome": "microbiome"}
SETS = {"bladder": "bladder tumours", "olf": "olfactory cells", "ovarian": "ovarian tumours", "gfrn": "growth factor signals",
        "tuberculosis": "tuberculosis", "sister": "sister study", "aging": "ageing", "multipro_dia": "cell lines, DIA",
        "multipro_dda": "cell lines, DDA", "quartet_metabolites": "quartet family", "bioheart": "BioHEART",
        "sacurine": "sacurine", "diabetes": "diabetes", "bowel": "bowel disease"}
SHOWN = {"combat": BLUE, "shrink": ORANGE, "limma": "#00b894", "sva": "#6a4ce2", "zscore": "#f2a600"}


def corrections():
    d = results("bulk_benchmark_results.csv")
    families = {m: f for f, members in FAMILIES.items() for m in members}
    real, effect = d[d.part == "real error by dataset"], d[d.part == "simulated error by effect"]
    names = {"all": "all features shift", "few": "few features shift", "spread": "shift and spread", "drift": "drift in the run"}
    parts = [
        real.assign(group="Real data", criterion=real.type.map(KINDS), dataset=real.setting),
        effect.assign(group="Simulated data", criterion=effect.setting.map(names), dataset=effect.setting),
        d[d.part == "change without a batch effect"].assign(group="No batch effect", dataset=lambda t: t.setting,
                                                            criterion=lambda t: "change, " + t.setting),
    ]
    both = pd.concat(parts)
    plots.plot_scoreboard(both, lower=list(both.criterion.unique()), families=families).savefig(
        HERE / "figures" / "benchmark.png", dpi=130)
    against_combat(d, real)
    conditions(d)
    group_tests(d)
    times()


def against_combat(d, real):
    """Error of shrink and limma relative to ComBat, for every real dataset."""
    w = np.log(real.pivot(index="setting", columns="method", values="value"))
    kind = real.drop_duplicates("setting").set_index("setting").type
    order = [n for k in KINDS for n in sorted(kind.index[kind == k], key=lambda n: w["shrink"][n] - w.combat[n])]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.axvline(1, color=INK, linewidth=1)
    for m in ("limma", "shrink"):
        ax.scatter(np.exp(w[m] - w.combat)[order], range(len(order)), s=52, color=SHOWN[m], label=m, zorder=3,
                   edgecolor="white", linewidth=0.8)
    for i, n in enumerate(order):
        ends = np.exp([w.limma[n] - w.combat[n], w["shrink"][n] - w.combat[n]])
        ax.plot(ends, [i, i], color="#cccccc", linewidth=1.6, zorder=2)
        if i and kind[n] != kind[order[i - 1]]:
            ax.axhline(i - 0.5, color="#e6e6e6", linewidth=0.8)
    all_sets = d[d.part == "shrink relative to combat"].iloc[0]
    y = len(order) + 0.5
    ax.plot([all_sets.low, all_sets.high], [y, y], color=ORANGE, linewidth=2)
    ax.scatter(all_sets.value, y, marker="D", s=52, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.8)
    ax.set_yticks([*range(len(order)), y], [*(f"{SETS[n]}  ({KINDS[kind[n]]})" for n in order), "shrink, mean and 95% interval"])
    ax.set_ylim(y + 0.7, -0.7)
    ax.set_xscale("log")
    ticks = [0.35, 0.5, 0.7, 1, 1.4]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    bare(ax)
    heading(ax, "Error relative to ComBat, 14 real datasets", "Left of the line is better than ComBat")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 0.8))
    keep(fig, "benchmark_sets")


def conditions(d):
    """How the error depends on the study, in simulated data."""
    panels = {"strength": ("Strength of the batch effect", None), "size": ("Samples per batch", {"tiny": "3 to 11", "medium": "12 or more"}),
              "link": ("Batch related to biology", {"0": "none", "0.5": "some", "0.9": "strong"}),
              "hidden": ("Biology nobody declared", {"0": "none", "0.3": "some", "0.6": "much"})}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharey=True)
    for ax, (part, (title, names)) in zip(axes, panels.items()):
        t = d[d.part == f"simulated error by {part}"].pivot(index="setting", columns="method", values="value")
        t = t.drop(columns="none")
        t = t.loc[list(names)] if names else t.loc[sorted(t.index, key=float)]
        for m in sorted(t, key=lambda m: m in SHOWN):
            ax.plot(range(len(t)), t[m], color=SHOWN.get(m, "#cfcfcf"), linewidth=2 if m in SHOWN else 1.2, marker="o",
                    markersize=5 if m in SHOWN else 0)
        ax.axhline(1, color=SOFT, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xticks(range(len(t)), names.values() if names else [f"{float(v):g}" for v in t.index])
        ax.set_xlim(-0.2, len(t) - 0.8)
        ax.set_yscale("log")
        ax.set_yticks([0.5, 0.7, 1, 1.5, 2, 3], ["0.5", "0.7", "1", "1.5", "2", "3"])
        ax.minorticks_off()
        bare(ax, "y")
        heading(ax, title)
    axes[0].set_ylabel("Error relative to no correction", fontsize=8.5, color=SOFT)
    handles = [plt.Line2D([], [], color=c, marker="o", linewidth=2, markersize=5, label=m) for m, c in SHOWN.items()]
    handles.append(plt.Line2D([], [], color="#cfcfcf", linewidth=1.2, label="other methods"))
    handles.append(plt.Line2D([], [], color=SOFT, linewidth=1, linestyle=(0, (4, 3)), label="no correction"))
    fig.legend(handles=handles, loc="lower center", ncols=7, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    keep(fig, "benchmark_conditions")


def group_tests(d):
    """False positives and power of tests between groups."""
    names = {"test_groups": "test_groups", "fixed_batches": "batch as a fixed effect, as in limma", "none": "t-test, no correction",
             "shrink": "t-test after shrink", "combat": "t-test after ComBat", "limma": "t-test after limma",
             "sva": "t-test after SVA", "center_mean": "t-test after centring"}
    false, power = (d[d.part == f"{s}, simulated"].pivot(index="method", columns="setting", values="value").loc[list(names)]
                    for s in ("false_positives", "power"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, t, title, sub in zip(axes, (false, power), ("False positives", "Real differences found"),
                                 ("Simulated features without a group difference. Dashed: the promised 5%",
                                  "Of little use where false positives are above 5%")):
        for i, row in enumerate(t[["0", "0.9"]].to_numpy()):
            ax.plot(row, [i, i], color="#cccccc", linewidth=2, zorder=1)
        for c, label, colour in (("0", "groups balanced over batches", BLUE), ("0.9", "groups very uneven", ORANGE)):
            ax.scatter(t[c], range(len(t)), s=46, color=colour, label=label, zorder=2, edgecolor="white", linewidth=0.6)
        ax.axhline(1.5, color="#cccccc", linewidth=0.8)
        ax.set_yticks(range(len(t)), names.values())
        ax.set_ylim(len(t) - 0.5, -0.5)
        ax.set_xlim(0, None)
        ticks = np.arange(0, t.to_numpy().max(), 0.05 if ax is axes[0] else 0.1)
        ax.set_xticks(ticks, [f"{v:.0%}" for v in ticks])
        bare(ax)
        heading(ax, title, sub)
    axes[0].axvline(0.05, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    keep(fig, "benchmark_tests")


def times():
    t = results("time_benchmark_results.csv").pivot(index="method", columns="features", values="seconds")
    t = t.sort_values(1000, ascending=False)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for i, (small, large) in enumerate(t[[200, 1000]].to_numpy()):
        ax.plot([small, large], [i, i], color="#cccccc", linewidth=2, zorder=1)
    ax.scatter(t[200], range(len(t)), s=42, color="#8dbcf0", label="200 features", zorder=2)
    ax.scatter(t[1000], range(len(t)), s=42, color=BLUE, label="1,000 features", zorder=2)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1, 10, 100, 1000], ["0.01 s", "0.1 s", "1 s", "10 s", "100 s", "1,000 s"])
    ax.minorticks_off()
    ax.set_yticks(range(len(t)), t.index)
    bare(ax)
    heading(ax, "Time for one correction", "Median, 128 samples in 4 batches, one processor core")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    keep(fig, "benchmark_time")


def detections():
    d = results("detection_benchmark_results.csv")
    wide = lambda part: d[d.part == part].pivot(index="method", columns="setting", values="value")
    alarms, real = wide("false alarms, simulated"), wide("false alarms, real, by samples per batch")
    order = alarms["related to group"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    panels = [(alarms.loc[order], ["balanced", "related to group"], ["Groups balanced over batches", "Groups uneven over batches"],
               "Simulated data"),
              (real.reindex(order), ["10", "4"], ["10 samples per batch", "4 samples per batch"], "Real batches split at random")]
    for ax, (t, columns, labels, title) in zip(axes, panels):
        t.columns = t.columns.astype(str)
        for i, row in enumerate(t[columns].to_numpy()):
            ax.plot(row, [i, i], color="#cccccc", linewidth=2, zorder=1)
        for c, label, colour in zip(columns, labels, (BLUE, ORANGE)):
            ax.scatter(t[c], range(len(t)), s=44, color=colour, label=label, zorder=2, edgecolor="white", linewidth=0.6)
        ax.axvline(0.05, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_yticks(range(len(t)), t.index)
        ax.set_ylim(len(t) - 0.5, -0.5)
        ax.set_xlim(-0.02, 0.7)
        ax.set_xticks([0, 0.05, 0.2, 0.4, 0.6], ["0", "5%", "20%", "40%", "60%"])
        bare(ax)
        heading(ax, title, "False alarms: data without a batch effect. Dashed: the promised 5%")
        ax.legend(frameon=False, fontsize=8.5, loc="lower right" if ax is axes[1] else "upper right")
    fig.tight_layout()
    keep(fig, "detection_alarms")

    kinds = {"random": "a shift in\nevery feature", "dense": "a common shift\nin all features", "sparse": "a shift in\na few features",
             "scale": "biology\nstretched", "noise": "more noise"}
    s = wide("separation, simulated")[list(kinds)]
    s = s.loc[s.mean(axis=1).sort_values(ascending=False).index].rename(columns=kinds)
    p = wide("power, real, by samples per batch")
    p = p.loc[p["10"].sort_values(ascending=False).index] if "10" in p else p
    p.columns = [f"{c} samples\nper batch" for c in p.columns]
    p = p[sorted(p.columns, key=lambda c: int(c.split()[0]))].rename(index={"feature_scale": "feature_scale *"})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6), width_ratios=[5, 3])
    table(axes[0], s, 0.5, 1, "Telling data with and without a batch effect apart", "Simulated data. 1 is always right, 0.5 is guessing")
    table(axes[1], p, 0, 1, "Real batch effects found", "Share of comparisons of two real batches with an alarm", "{:.0%}")
    axes[1].set_ylim(len(s) - 0.5, -0.5)
    axes[1].xaxis.set_ticks_position("none")
    axes[1].tick_params(axis="x", labelbottom=False)
    for k, c in enumerate(p.columns):
        axes[1].text(k, len(p) - 0.3, c, ha="center", va="top", fontsize=8.5, color=INK)
    axes[1].text(-0.5, len(p) + 1.4, "* Not to be trusted here: with 4 samples per batch\n   it raises an alarm in 60% of comparisons\n"
                 "   without a batch effect.", fontsize=8.5, color=SOFT, va="top", linespacing=1.4)
    fig.tight_layout()
    keep(fig, "detection")


def helpers():
    d = results("helper_benchmark_results.csv")
    needs = {"ratio": "pooled sample", "ruvg": "control features", "ruv3": "pooled sample and control features",
             "standard_mean": "internal standards", "nomis": "internal standards", "ccmn": "internal standards",
             "bmis": "internal standards, pooled sample", "ruvseq": "control genes"}
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 6.2), height_ratios=[9, 3])
    for ax, scale, title in zip(axes, ("log", "counts"), ("Measured intensities", "Sequencing counts")):
        t = d[(d.scale == scale) & (d.method != "none")].pivot(index="method", columns=["score", "unwanted"], values="value")
        t = t[[("rmse", "batch"), ("rmse", "sample"), ("effect_rmse", "batch"), ("effect_rmse", "sample")]]
        t = t.loc[t["rmse"].mean(axis=1).sort_values().index]
        t.index = [f"{m}  ({needs[m]})" if m in needs else m for m in t.index]
        t.columns = ["values,\nbatches differ", "values,\nsamples differ too", "group difference,\nbatches differ",
                     "group difference,\nsamples differ too"]
        table(ax, t, 0, 1, title, "Error relative to no correction. Lower and darker is better", dark_is_low=True)
    fig.tight_layout()
    keep(fig, "helpers")


def cells():
    d = results("cell_benchmark_results.csv")
    d = d.assign(name=d.method.map(CELL_NAMES).fillna(d.method))
    # Not every method ran on the ATAC data, so an average over all three would not be fair.
    single = d[d.type.isin(["Bio conservation", "Batch correction"]) & (d.dataset != "atac")]
    r = pd.DataFrame({"method": single.name, "criterion": single.metric, "value": single.value, "dataset": single.dataset,
                      "group": single.type.map({"Bio conservation": "Biology kept", "Batch correction": "Batches mixed"})})
    plots.plot_scoreboard(r.sort_values("group", ascending=False, kind="stable")).savefig(HERE / "figures" / "cells.png", dpi=130)

    total = d[d.type == "Aggregate score"].pivot(index=["dataset", "name"], columns="metric", values="value")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    labels = []
    for ax, (key, title) in zip(axes, CELL_SETS.items()):
        t = total.loc[key]
        best = t.Total.idxmax()
        colour = [SOFT if m == "no integration" else ORANGE if "told" in m else BLUE for m in t.index]
        ax.scatter(t["Batch correction"], t["Bio conservation"], s=48, color=colour, edgecolor="white", linewidth=0.7, zorder=3)
        texts = [ax.text(x, y, m, fontsize=8, color=INK, fontweight="bold" if m == best else "normal")
                 for m, x, y in zip(t.index, t["Batch correction"], t["Bio conservation"])]
        ax.margins(0.36, 0.12)
        labels.append((ax, texts, t["Batch correction"].to_numpy(), t["Bio conservation"].to_numpy()))
        bare(ax, "both")
        heading(ax, title, "Bold: best total. The scales differ between panels")
        ax.set_xlabel("Batches mixed →", fontsize=8.5, color=SOFT)
    axes[0].set_ylabel("Biology kept →", fontsize=8.5, color=SOFT)
    fig.tight_layout()  # Labels are placed last, because this changes the panels.
    for part in labels:
        spread(*part)
    keep(fig, "cells_tradeoff")
    folder = Path.home() / ".cache/deepbatch/real/cells/pancreas"
    if (folder / "maps.pkl").exists():
        maps(pd.read_pickle(folder / "maps.pkl"), pd.read_csv(folder / "obs.csv", index_col=0), total.loc["pancreas"])


def spread(ax, texts, x, y):
    """Move each label to the free place nearest its point."""
    fig = ax.figure
    fig.canvas.draw()
    taken = [matplotlib.transforms.Bbox.from_bounds(px - 4, py - 4, 8, 8) for px, py in ax.transData.transform(np.c_[x, y])]
    inside = ax.get_window_extent()
    for t, px, py in zip(texts, x, y):
        size = t.get_window_extent()
        px, py = ax.transData.transform((px, py))
        options = [(px + dx * (7 if abs(dx) == 1 else 0) - (size.width if dx < 0 else size.width / 2 if dx == 0 else 0),
                    py + dy - size.height / 2) for r in (0, 11, 20, 30, 42) for dx in (1, -1, 0) for dy in ((r, -r) if r else (0,))
                   if r or dx]
        boxes = [matplotlib.transforms.Bbox.from_bounds(a, b, size.width, size.height) for a, b in options]
        cost = [sum(b.overlaps(o) for o in taken) + 5 * (not inside.contains(b.x0, b.y0) or not inside.contains(b.x1, b.y1))
                for b in boxes]
        b = boxes[int(np.argmin(cost))]
        taken.append(b)
        t.set_position(ax.transData.inverted().transform((b.x0, b.y0)))
        t.set_va("bottom")
        near = min(max(px, b.x0), b.x1), min(max(py, b.y0), b.y1)
        if np.hypot(near[0] - px, near[1] - py) > 10:
            a, c = ax.transData.inverted().transform([(px, py), near])
            ax.plot([a[0], c[0]], [a[1], c[1]], color="#999999", linewidth=0.7, zorder=2)


def maps(points, obs, total):
    """Two UMAP maps for every method: batches above, cell types below."""
    names = [m for m in total.Total.sort_values(ascending=False).index if m != "no integration"]
    names = ["no integration", *names]
    back = {CELL_NAMES.get(m, m): m for m in points}
    rng = np.random.default_rng(0)
    palette = [*plots.COLORS, "#7a4a2b", "#9fb8d9", "#b5b5b5", "#c9b6f2", "#7fd6bd", "#333333"]
    rows = -(-len(names) // 6)
    fig, axes = plt.subplots(2 * rows, 6, figsize=(15, 5 * rows))
    for ax in axes.flat:
        ax.set_axis_off()
    for k, column in enumerate(("batch", "cell_type")):
        levels = obs[column].value_counts().index
        for i, m in enumerate(names):
            ax, xy = axes[2 * (i // 6) + k, i % 6], np.asarray(points[back[m]])
            order = rng.permutation(len(xy))
            ax.scatter(*xy[order].T, s=1.2, c=[palette[levels.get_loc(v) % len(palette)] for v in obs[column].iloc[order]],
                       linewidth=0, rasterized=True)
            if k == 0:
                ax.set_title(f"{m}\ntotal {total.Total[m]:.2f}", fontsize=9, color=INK)
        handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=5, color=palette[n % len(palette)], label=v)
                   for n, v in enumerate(levels)]
        fig.legend(handles=handles, title="Upper maps: technique" if k == 0 else "Lower maps: cell type", loc="upper left",
                   bbox_to_anchor=(0.99, 0.95 - 0.42 * k), frameon=False, fontsize=8, title_fontsize=8.5, alignment="left")
    fig.tight_layout()
    keep(fig, "cells_maps")


if __name__ == "__main__":
    wanted = sys.argv[1:] or [
        "methods",
        "choosing",
        "benchmark",
        *(f.stem for f in sorted((HERE / "tutorials").glob("*.py"))),
    ]
    for name in wanted:
        {"methods": methods, "choosing": choosing, "benchmark": benchmark}.get(name, lambda: tutorial(name))()
        print("built", name)
