"""Searchable list of detection and correction methods, shared with the R package."""
import json
from pathlib import Path

import pandas as pd

DATA_TYPES = ("rnaseq", "scrna", "atac", "scatac", "proteomics", "metabolomics", "methylation", "microarray",
              "microbiome", "cytometry", "spatial", "imaging")


def _options(name):
    from .integration import COUNT_METHODS, INTEGRATION_METHODS
    from .methods import CORRECT_METHODS
    table = next((t for t in (CORRECT_METHODS, COUNT_METHODS, INTEGRATION_METHODS) if name in t), None)
    return ", ".join(f"{k}={v!r}" for k, v in table.options(name).items()) if table else ""


def list_methods(task=None, data=None, available=None, have=None):
    """Tabulate methods.

    task: 'detect' or 'correct'. available=True keeps methods that run today
    from Python. data: a name in DATA_TYPES. have: what the study provides, for
    example ['batch', 'order']; methods needing anything else are dropped.
    The column 'options' shows the Python settings of a correction with their defaults.
    """
    if data is not None and data not in DATA_TYPES:
        raise ValueError(f"Unknown data type '{data}'. Choose from: {', '.join(DATA_TYPES)}.")
    rows = json.loads(Path(__file__).with_name("methods.json").read_text(encoding="utf-8"))
    out = []
    for r in rows:
        if (task and r["task"] != task) or (data and not {"any", data} & set(r["data"])):
            continue
        if have is not None and set(r["needs"]) - set(have):
            continue
        if available is not None and (r["python"]["status"] != "planned") != available:
            continue
        out.append({"id": r["id"], "title": r["title"], "task": r["task"], "data": ", ".join(r["data"]),
                    "needs": ", ".join(r["needs"]), "options": _options(r["id"]), "python": r["python"]["status"],
                    "python_package": r["python"]["package"], "r": r["r"]["status"],
                    "r_package": r["r"]["package"], "licence": r["licence"], "note": r["note"]})
    return pd.DataFrame(out, columns=["id", "title", "task", "data", "needs", "options", "python", "python_package", "r",
                                      "r_package", "licence", "note"])
