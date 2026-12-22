"""Searchable list of detection and correction methods and their papers, shared with the R package."""
import json
from pathlib import Path

import pandas as pd

DATA_TYPES = ("rnaseq", "scrna", "atac", "scatac", "proteomics", "metabolomics", "methylation", "microarray",
              "microbiome", "cytometry", "spatial", "imaging")


def _shipped(name):
    return json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))


def _options(name):
    from .integration import COUNT_METHODS, INTEGRATION_METHODS
    from .methods import CORRECT_METHODS
    table = next((t for t in (CORRECT_METHODS, COUNT_METHODS, INTEGRATION_METHODS) if name in t), None)
    return ", ".join(f"{k}={v!r}" for k, v in table.options(name).items()) if table else ""


def list_methods(task=None, data=None, available=None, have=None):
    """Tabulate methods.

    task: 'detect' or 'correct'. available=True keeps methods that run today
    from Python. data: a name in DATA_TYPES. have: what the study provides, for
    example ['batch', 'protected', 'order']; methods needing anything else are dropped.
    The column 'options' shows the Python settings of a correction with their defaults.
    'python' and 'r' tell how a method runs in each language: 'native' (our own
    code), 'wrapper' (through the package named beside it) or 'absent' (not
    available in this language). 'cite' and 'doi' name the paper, 'use_when' says
    when a method suits, and 'avoid_when' what it assumes or when it fails.
    """
    if data is not None and data not in DATA_TYPES:
        raise ValueError(f"Unknown data type '{data}'. Choose from: {', '.join(DATA_TYPES)}.")
    out = []
    for r in _shipped("methods.json"):
        if (task and r["task"] != task) or (data and not {"any", data} & set(r["data"])):
            continue
        if have is not None and set(r["needs"]) - set(have):
            continue
        if available is not None and (r["python"]["status"] != "absent") != available:
            continue
        out.append({"id": r["id"], "title": r["title"], "task": r["task"], "data": ", ".join(r["data"]),
                    "needs": ", ".join(r["needs"]), "options": _options(r["id"]), "python": r["python"]["status"],
                    "python_package": r["python"]["package"], "r": r["r"]["status"],
                    "r_package": r["r"]["package"], "licence": r["licence"], "note": r["note"], "cite": r["cite"],
                    "doi": r["doi"], "use_when": r["use_when"], "avoid_when": r["avoid_when"]})
    return pd.DataFrame(out, columns=["id", "title", "task", "data", "needs", "options", "python", "python_package",
                                      "r", "r_package", "licence", "note", "cite", "doi", "use_when", "avoid_when"])


def _papers(ids):
    """The papers behind the given methods, each one once, by DOI in the order of the methods."""
    doi, papers = {m["id"]: m["doi"] for m in _shipped("methods.json")}, _shipped("references.json")
    return {doi[i]: papers[doi[i]] for i in ids if doi[i]}


def cite_methods(ids, bibtex=False):
    """References for the papers behind the given methods, one per line.

    ids: one or more ids from `list_methods`. bibtex=True returns BibTeX entries
    to save as a .bib file. A paper shared by several methods is given once, and
    methods without a paper are named at the end. Works offline.
    """
    ids = list(dict.fromkeys([ids] if isinstance(ids, str) else ids))
    source = {m["id"]: m["cite"] for m in _shipped("methods.json")}
    unknown = [i for i in ids if i not in source]
    if unknown:
        raise ValueError(f"Unknown methods: {', '.join(map(str, unknown))}. `list_methods` shows all ids.")
    out = [p["bibtex" if bibtex else "text"] for p in _papers(ids).values()]
    for kind, text in (("deepbatch", "part of deepbatch itself. Cite the package and its version."),
                       ("Standard practice", "standard practice, without a paper to cite.")):
        named = [i for i in ids if source[i] == kind]
        if named:
            out.append(f"{'% ' if bibtex else ''}{', '.join(named)}: {text}")
    return "\n".join(out)
