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
import pandas as pd

import deepbatch as db
from deepbatch import plots
from deepbatch.registry import _shipped

matplotlib.use("Agg")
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
    box(26, 25, 40, "Does every batch have two or more samples?")
    arrow((26, 36.4), (26, 28.6), "no")
    box(76, 18, 38, "limma", True)
    arrow((46, 23.5), (57, 19.5), "no", dx=-1, dy=-1.8)
    box(26, 9, 40, "combat, the default\nshrink if you want a gentler correction", True)
    arrow((26, 21.4), (26, 12.6), "yes")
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


def benchmark():
    d = pd.read_csv(HERE.parent / "examples" / "correction_benchmark_results.csv")
    use = {"held-out relative error": "Held-out real data", "simulated relative error": "Simulated data"}
    r = d[d.part.isin(use) & (d.method != "auto")].assign(
        group=lambda t: t.part.map(use), criterion=lambda t: t.setting.str.replace("_", " ")
    )
    r = r.sort_values("group", kind="stable")
    linear, scale, hidden = "Linear models", "Centring and scaling", "Hidden factors"
    families = {
        "none": "None",
        "limma": linear,
        "combat": linear,
        "shrink": linear,
        "center_mean": scale,
        "center_median": scale,
        "zscore": scale,
        "quantile": scale,
        "eigenms": hidden,
        "sva": hidden,
    }
    plots.plot_scoreboard(r, lower=list(r.criterion.unique()), families=families).savefig(
        HERE / "figures" / "benchmark.png", dpi=130
    )
    e = r.assign(dataset=r.criterion, criterion="Relative error")
    plots.plot_ranks(e, lower="Relative error").savefig(HERE / "figures" / "benchmark_ranks.png", dpi=130)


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
