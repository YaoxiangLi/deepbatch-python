"""The `deepbatch` command: check, correct and report from a terminal."""
import argparse
import sys
import warnings

import pandas as pd

from ._table import CORRECT_METHODS
from .detection import DETECT_ALL, detect
from .methods import correct
from .presets import PRESETS, prepare
from .readers import read_table
from .registry import list_methods
from .report import report


def _parser():
    p = argparse.ArgumentParser(prog="deepbatch", description="Find and remove batch effects in omics tables.")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")
    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("table", help="measurements: csv, tsv or xlsx")
    data.add_argument("samples", help="sample table, with sample names in its first column")
    data.add_argument("--type", default="generic", choices=list(PRESETS), help="kind of data (default: %(default)s, "
                      "used as supplied)")
    data.add_argument("--rows", action="store_true", help="samples are in the rows of the table, not in the columns")
    data.add_argument("--batch", default="batch", help="batch column (default: %(default)s)")
    data.add_argument("--protect", nargs="+", default=[], metavar="COLUMN", help="biology to keep, such as the group")
    data.add_argument("--seed", type=int, default=0, help="random seed (default: %(default)s)")
    fix = argparse.ArgumentParser(add_help=False)
    fix.add_argument("--method", default="auto", help="a name from 'deepbatch methods' (default: %(default)s)")
    fix.add_argument("--reference", default="reference", help="column that marks QC or reference samples")
    fix.add_argument("--order", default="order", help="run-order column")
    d = sub.add_parser("detect", parents=[data], help="test for batch effects and print a table")
    d.add_argument("--tests", nargs="+", metavar="TEST", choices=[*DETECT_ALL, "all"], help="names of the tests, or all")
    c = sub.add_parser("correct", parents=[data, fix], help="write a corrected table")
    c.add_argument("-o", "--out", default="corrected.csv", help="file to write (default: %(default)s)")
    r = sub.add_parser("report", parents=[data, fix], help="write an HTML report")
    r.add_argument("-o", "--out", default="report.html", help="file to write (default: %(default)s)")
    m = sub.add_parser("methods", help="list the methods")
    m.add_argument("--task", choices=["detect", "correct"])
    m.add_argument("--data", help="kind of data, for example proteomics")
    for each in (d, m):
        each.add_argument("-o", "--out", help="write a csv file and print nothing")
    return p


def _write(table, path, **options):
    name = path.lower().removesuffix(".gz")
    if name.endswith(".xlsx"):
        table.to_excel(path, **options)
    else:
        table.to_csv(path, sep="\t" if name.endswith((".tsv", ".txt")) else ",", **options)


def _show(table, out):
    if out:
        _write(table, out, index=False)
    else:
        with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 200,
                               "display.max_colwidth", 80):
            print(table.to_string(index=False))


def _run(a):
    if a.command == "methods":
        t = list_methods(a.task, a.data)
        return _show(t[["id", "title", "task", "python", "r"]], a.out)
    study = read_table(a.table, a.samples, samples="rows" if a.rows else "columns")
    ready = prepare(study.matrix, study.obs, a.type, batch=a.batch)
    x, obs, common = ready.matrix, ready.obs, dict(batch=a.batch, protected=a.protect)
    for step in ready.steps:
        print(step, file=sys.stderr)
    if a.command == "detect":
        tests = "all" if a.tests and "all" in a.tests else a.tests
        found = detect(x, obs, methods=tests, seed=a.seed, **common)
        for message in found.design.messages:
            print(message, file=sys.stderr)
        return _show(found.table.fillna({"metric": ""}), a.out)
    common.update(method=a.method, reference=a.reference, order=a.order)
    if a.command == "correct":
        seeded = a.method in CORRECT_METHODS and "seed" in CORRECT_METHODS.options(a.method)
        got = correct(x, obs, **common, **({"seed": a.seed} if seeded else {}))
        _write(got.matrix if a.rows else got.matrix.T, a.out)
        print(f"Corrected with '{got.method}'. {got.reason}", *got.warnings, sep="\n", file=sys.stderr)
    else:
        raw = study.matrix[x.columns]
        raw = raw.where(raw > 0) if a.type in ("proteomics", "metabolomics") else raw
        report(x, obs, a.out, seed=a.seed, steps=ready.steps, raw=raw, **common)
    print(f"Wrote {a.out}", file=sys.stderr)


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        with warnings.catch_warnings():
            warnings.showwarning = lambda text, *_: print(f"Note: {text}", file=sys.stderr)
            _run(args)
    except (ValueError, KeyError, ImportError, OSError) as exc:
        text = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
        print(f"deepbatch: {text}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
