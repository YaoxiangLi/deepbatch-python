"""Readers for common omics tables. All return a Study with samples in rows."""
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd

from .integration import _module

# What each tool calls its columns and which rows to drop. The R package has the same file.
_LAYOUTS = json.loads(Path(__file__).with_name("layouts.json").read_text(encoding="utf-8"))
_RUN = r"\.(?:raw|d|mzx?ml|mzdata|cdf|wiff2?|dia|htrms|bam|sam)$"
_COMMA = r"(-?\d+),(\d+(?:[eE][-+]?\d+)?)"  # A number with a decimal comma.
_MISSING = ["", "NA", "NaN", "N/A", "n/a", "#N/A", "null", "NULL", "None", "Filtered"]  # Not nan, which is a fly gene.


@dataclass
class Study:
    """Raw measurements, sample metadata and feature annotation."""
    matrix: pd.DataFrame
    obs: pd.DataFrame
    features: pd.DataFrame
    data_type: str | None = None

    def with_obs(self, obs):
        """Attach sample metadata by sample name; every measured sample needs a row."""
        missing = self.matrix.index.difference(obs.index)
        if len(missing):
            raise ValueError(f"No metadata for {len(missing)} samples, for example: {', '.join(map(str, missing[:3]))}.")
        if not obs.index.is_unique:
            raise ValueError("Sample names in the metadata must be unique.")
        extra = obs.loc[self.matrix.index]
        keep = self.obs[[c for c in self.obs if c not in extra]]
        return Study(self.matrix, pd.concat([keep, extra], axis=1), self.features, self.data_type)


def _start(path):
    """The first bytes of a file, which tell its type; names and endings are often wrong."""
    with open(path, "rb") as f:
        return f.read(8)


def _open(path):
    zipped = _start(path).startswith(b"\x1f\x8b")
    return (gzip.open if zipped else open)(path, "rt", encoding="utf-8-sig", errors="replace", newline="")


def _load(path, sheet=0, header=0):
    """Read a CSV, TSV or Excel table. Without a header, all cells stay text."""
    options = {"header": header, "na_values": _MISSING, "keep_default_na": False}
    if header is None:
        options["dtype"] = str
    start = _start(path)
    if start.startswith(b"\xd0\xcf\x11\xe0"):
        raise ValueError(f"{path} is in the old Excel format. Save it as .xlsx or CSV.")
    if start.startswith(b"PK"):
        _module("openpyxl", "excel")
        raw = pd.read_excel(path, sheet_name=sheet, engine="openpyxl", **options)
    else:
        raw = _load_text(path, **options)
    if header is None:
        return raw
    raw.columns = [re.sub(r"^Unnamed: \d+$", "", str(c)) for c in raw]
    return raw.loc[:, (raw.columns != "") | raw.notna().any().to_numpy()]


def _load_text(path, header, **options):
    with _open(path) as f:
        lines = [line.rstrip("\r\n") for line, _ in zip(f, range(50))]
        # featureCounts and biom write a comment above the header.
        skip = next((i for i, line in enumerate(lines) if "\t" in line or not line.startswith("# ")), 0)
        plain = [re.sub('"[^"]*"', "", line) for line in lines[skip:]] or [""]
        sep = next((s for s in "\t;, " if s in plain[0]), ",")
        cells = [c.strip('" ') for line in lines[skip + 1:] for c in line.split(sep)]
        # Cells such as 1,234 may also have a comma between thousands, so they do not decide.
        comma = (sep != "," and any(re.fullmatch(r"(?!-?[1-9]\d{0,2},\d{3}$)" + _COMMA, c) for c in cells)
                 and not any(re.fullmatch(r"-?\d+\.\d+", c) for c in cells))
        if header is None:
            options["names"] = range(max(line.count(sep) for line in plain) + 1)
        f.seek(0)
        raw = pd.read_csv(f, sep=sep, decimal="," if comma else ".", header=header, skiprows=skip, low_memory=False,
                          **options)
    if comma and header is None:
        raw = raw.replace(f"^{_COMMA}$", r"\1.\2", regex=True)
    if not isinstance(raw.index, pd.RangeIndex):  # R writes row names without a heading.
        raw = raw.rename_axis("").reset_index()
    return raw


def _text(values):
    """Names as text. Whole numbers stay whole, also in a column with gaps."""
    whole = lambda v: isinstance(v, (float, np.floating)) and float(v).is_integer()
    return pd.Series(["NA" if pd.isna(v) else str(int(v)) if whole(v) else str(v) for v in values], dtype=object)


def _unique(names):
    names = _text(names)
    n = names.groupby(names).cumcount()
    return pd.Index(np.where(n > 0, names + "_" + (n + 1).astype(str), names))


def _numbers(values):
    """Convert cells to numbers. Text is an error, so that it cannot pass for a missing value."""
    x = values.apply(pd.to_numeric, errors="coerce").astype(float)
    text = (x.isna() & values.notna() & values.ne("nan")).to_numpy()
    if text.any():
        names = ", ".join(map(str, values.columns[text.any(axis=0)][:5]))
        raise ValueError(f"Non-numeric values in: {names}, for example '{values.to_numpy(object)[text][0]}'. "
                         "Drop annotation columns first.")
    return x


def _study(values, samples, features, data_type, obs=None, zero_missing=False):
    x = _numbers(values).T
    x.index, x.columns = pd.Index(samples).astype(str).rename(None), features.index
    if not x.index.is_unique:
        raise ValueError("Sample names must be unique.")
    if zero_missing:
        x = x.where(x > 0)
    return Study(x, pd.DataFrame(index=x.index) if obs is None else obs.set_axis(x.index), features, data_type)


def _key(name):
    """Compare names without case, punctuation or the difference between -ise and -ize."""
    return re.sub("[^a-z0-9]", "", str(name).lower()).replace("z", "s")


def _typed(table):
    """Turn text columns that hold only numbers into numbers."""
    def convert(c):
        x = pd.to_numeric(c, errors="coerce")
        return x if x.notna().sum() == c.notna().sum() else c
    return table.apply(convert)


def _bare(names):
    """Run names without the folder and the ending of the raw file."""
    return [re.sub(_RUN, "", re.sub(r".*[/\\]", "", str(n)), flags=re.I) for n in names]


def _check_columns(raw, names):
    lost = [str(n) for n in names if n not in raw]
    if lost:
        raise ValueError(f"No column '{', '.join(lost[:5])}'. This file has: {', '.join(raw.columns[:10])}.")


def _sample_columns(raw, known):
    """Columns named like raw files or, without such names, all number columns that the tool does not explain."""
    rest = [c for c in raw if c not in known]
    number = lambda c: pd.to_numeric(raw[c], errors="coerce").notna().any() or raw[c].isna().all()
    return [c for c in rest if re.search(_RUN, c, re.I)] or [c for c in rest if number(c)]


def _wide(raw, tool, quantity="", samples=None):
    """Read a table with one row per feature and one column per sample, as layouts.json describes it for the tool."""
    layout = _LAYOUTS[tool]
    ids = [c for c in layout["ids"] if c in raw]
    if not ids:
        raise ValueError(f"This does not look like {layout['what']}. Columns looked for: {', '.join(layout['ids'])}.")
    flags = {c: p for c, p in layout.get("drop", {}).items() if c in raw}
    drop = np.zeros(len(raw), bool)
    for column, pattern in flags.items():
        drop |= raw[column].astype(object).fillna("").astype(str).str.contains(pattern).to_numpy()
    if len(raw) and drop.all():
        raise ValueError(f"No rows are left after filtering by {', '.join(flags)}.")
    raw, obs = raw[~drop], None
    if "columns" in layout:
        part = pd.Series(raw.columns).str.extract(layout["columns"].replace("{quantity}", re.escape(quantity)))
        info = part["quantity"].isna().to_numpy()
        use = ~info & part["quantity"].map(_key).eq(_key(quantity)).to_numpy()
        if not use.any():
            found = ", ".join(dict.fromkeys(part["quantity"].dropna()))
            raise ValueError(f"No '{quantity}' sample columns found. " + (
                f"This file has: {found}." if found else f"They look like '{layout['example']}'."))
        samples = part.loc[use, "sample"]
        obs = part.loc[use].drop(columns=["quantity", "sample"]).replace("", np.nan).dropna(axis=1, how="all")
    else:
        use = raw.columns.isin(_sample_columns(raw, layout["known"]) if samples is None else samples)
        if not use.any():
            raise ValueError(f"No sample columns found. This file has: {', '.join(raw.columns[:10])}.")
        samples, info = raw.columns[use], ~use
    if layout.get("files"):
        samples = _bare(samples)
    index = raw[ids].bfill(axis=1).iloc[:, 0]
    index = _unique(index.str.split(";").str[0] if layout.get("first_id") else index)
    keep = [c for c in raw.columns[info] if c in layout.get("info", raw.columns)]
    zeros = "data" not in layout or bool(re.search("count|nrof", quantity, re.I))
    return _study(raw.loc[:, use].set_axis(index), samples, raw[keep].set_axis(index), layout.get("data"), obs,
                  zero_missing=not zeros)


def read_table(path, metadata=None, *, samples="columns", id_column=0, data_type=None, sheet=0):
    """Read a CSV, TSV or Excel matrix, and optionally a metadata file keyed by sample name.

    samples: whether samples are in 'columns' (features in rows) or in 'rows'.
    """
    if samples not in ("columns", "rows"):
        raise ValueError("samples must be 'columns' or 'rows'.")
    raw = _load(path, sheet)
    id_column = raw.columns[id_column] if isinstance(id_column, int) else id_column
    _check_columns(raw, [id_column])
    raw = raw.set_index(id_column)
    if samples == "rows":
        raw = raw.T
    raw.index = _unique(raw.index)
    out = _study(raw, raw.columns, pd.DataFrame(index=raw.index), data_type)
    return out if metadata is None else out.with_obs(_metadata(metadata))


def _metadata(path):
    """A sample table keyed by its first column. QIIME 2 may add a row with the column types."""
    raw = _load(path)
    types = raw.iloc[:, 0].astype(str).str.startswith("#q2:")
    raw = _typed(raw[~types]) if types.any() else raw
    return raw.iloc[:, 1:].set_axis(pd.Index(_text(raw.iloc[:, 0])))


def read_maxquant(path, *, quantity="LFQ intensity"):
    """Read a MaxQuant proteinGroups.txt, dropping decoys, contaminants and site-only hits."""
    return _wide(_load(path), "maxquant", quantity)


def read_diann(path):
    """Read a DIA-NN protein-group, gene-group or precursor matrix (report.pg_matrix.tsv)."""
    return _wide(_load(path), "diann")


def read_fragpipe(path, *, quantity="MaxLFQ Intensity"):
    """Read a FragPipe combined_protein.tsv, dropping decoys and contaminants.

    quantity: the words after the sample name, such as 'MaxLFQ Intensity', 'Intensity' or 'Spectral Count'.
    """
    return _wide(_load(path), "fragpipe", quantity)


def read_spectronaut(path, *, quantity="PG.Quantity"):
    """Read a Spectronaut pivot report, whose sample columns look like '[1] run.raw.PG.Quantity'."""
    return _wide(_load(path), "spectronaut", quantity)


def read_proteome_discoverer(path, *, quantity="Abundance", sheet=0):
    """Read a Proteome Discoverer protein table, saved as text or Excel.

    Contaminants are dropped, and so are proteins that are not master proteins, because many repeat the values of
    their master protein. Samples are named by file and channel, such as F1 or F1_127N.
    quantity: 'Abundance', 'Abundances (Normalized)' or 'Abundances (Scaled)'.
    """
    s = _wide(_load(path, sheet), "proteome_discoverer", quantity)
    s.matrix.index = s.obs.index = s.matrix.index.str.replace(r"^(F\d+)[: ]+", r"\1_", regex=True)
    return s


def read_skyline(path, *, quantity=None):
    """Read a Skyline report or MSstats input: long tables with one row per transition, precursor or peptide and run.

    Peak areas are added up for each peptide or molecule and charge. Columns that describe a run go to obs.
    quantity: the value column. The default is the first of Area, Intensity, Total Area and Normalized Area.
    """
    raw = _load(path)
    names = {_key(c): c for c in reversed(raw.columns)}
    def find(what, *options):
        found = next((names[_key(o)] for o in options if _key(o) in names), None)
        if found is None and what:
            raise ValueError(f"No {what} column found. Columns looked for: {', '.join(options)}.")
        return found
    run = find("run", "Replicate Name", "Replicate", "Run", "File Name")
    value = find("value", *([quantity] if quantity else ["Area", "Intensity", "Total Area", "Normalized Area"]))
    molecule = find("peptide or molecule", "Peptide Modified Sequence", "Peptide Modified Sequence Monoisotopic Masses",
                    "Modified Sequence", "Peptide Sequence", "Peptide", "Molecule Name", "Molecule")
    protein = find(None, "Protein Name", "Protein", "Molecule List Name", "Molecule List")
    charge = find(None, "Precursor Charge", "Precursor Adduct")
    label = find(None, "Isotope Label Type", "Isotope Label")
    if protein:
        raw = raw[~_text(raw[protein]).str.fullmatch("decoys?", case=False).to_numpy()]
    ids = [c for c in (molecule, charge, label) if c and (c != label or raw[c].nunique() > 1)]
    raw = raw.assign(feature=["_".join(v) for v in zip(*(_text(raw[c]) for c in ids))], sample=_text(raw[run]).tolist())
    if _key(value) not in ("area", "intensity"):  # One value per precursor, repeated for each transition.
        raw = raw.drop_duplicates(["feature", "sample", value])
    x = _numbers(raw[[value]])[value].groupby([raw["feature"], raw["sample"]]).sum().unstack()
    x = x.loc[raw["feature"].unique(), raw["sample"].unique()]
    def constant(by, columns):
        groups = raw.groupby(by)
        same = [c for c in columns if raw[c].notna().any() and groups[c].nunique(dropna=False).max() == 1]
        return raw.drop_duplicates(by).set_index(by)[same].rename_axis(None)
    columns = [c for c in raw.columns if c not in (value, "feature", "sample")
               and not _key(c).startswith(("fragment", "product"))]
    obs = constant("sample", [c for c in columns if c not in (molecule, protein, charge, label)])
    info = constant("feature", [c for c in columns if c not in obs])
    kind = "metabolomics" if "olecule" in molecule else "proteomics"
    return _study(x, _bare(x.columns), info, kind, obs, zero_missing=True)


def read_msdial(path):
    """Read an MS-DIAL alignment export, including sample type, run order and batch."""
    raw = _load(path, header=None)
    where = np.argwhere(raw.iloc[:10].apply(lambda c: c.str.strip()).eq("Class").to_numpy())
    if not len(where):
        raise ValueError("This does not look like an MS-DIAL alignment export; no 'Class' row was found.")
    top, label = where[0]
    tags = raw.iloc[top:top + 6, label].str.strip().str.lower().tolist()
    if "file type" not in tags or "injection order" not in tags:
        raise ValueError("Expected 'File type' and 'Injection order' rows below 'Class'.")
    last = max(tags.index(t) for t in ("file type", "injection order", "batch id") if t in tags)
    header = raw.iloc[top + last + 1]
    kind = raw.iloc[top + tags.index("file type")].astype(str).str.strip()
    columns = [j for j in range(label + 1, raw.shape[1])
               if kind.iloc[j].lower() in ("sample", "qc", "blank", "standard")]
    body = raw.iloc[top + last + 2:]
    info = body.iloc[:, :label + 1].set_axis(header.iloc[:label + 1].astype(str), axis=1)
    index = _unique(info.iloc[:, 0].astype(str))
    names = header.iloc[columns].astype(str)
    obs = pd.DataFrame({"class": raw.iloc[top, columns].to_numpy(), "type": kind.iloc[columns].to_numpy(),
                        "order": pd.to_numeric(raw.iloc[top + tags.index("injection order"), columns]).to_numpy()},
                       index=pd.Index(names))
    obs.index.name = None
    if "batch id" in tags:
        obs["batch"] = raw.iloc[top + tags.index("batch id"), columns].to_numpy()
    obs["reference"] = obs["type"].str.lower().eq("qc")
    return _study(body.iloc[:, columns].set_axis(index), names, info.set_axis(index), "metabolomics", obs, True)


def read_mzmine(path, *, quantity="area"):
    """Read an MZmine feature table (CSV) of any version. quantity: 'area' or 'height'."""
    return _wide(_load(path), "mzmine", quantity)


def read_xcms(path, *, samples=None):
    """Read an XCMS feature table saved as CSV: feature values, with or without the feature definitions.

    Sample columns are those named like raw files or, without such names, the number columns that XCMS does not
    explain. If that picks the wrong ones, give the column names in samples.
    """
    raw = _load(path)
    mz, rt = (next((c for c in names if c in raw), None) for names in (("mzmed", "mz"), ("rtmed", "rt")))
    text = [c for c in raw.columns[:3] if raw[c].is_unique and pd.to_numeric(raw[c], errors="coerce").isna().all()]
    if not (mz and rt) and not (text and raw[text[0]].str.match(r"FT\d+$").all()):
        raise ValueError("This does not look like an XCMS feature table. Columns looked for: mzmed and rtmed, or mz "
                         "and rt, or feature names such as FT001.")
    if text:
        raw = raw.rename(columns={text[0]: "feature"})
    else:  # The names that xcms gives: rounded mass and time.
        raw.insert(0, "feature", [f"M{a:.0f}T{b:.0f}" for a, b in zip(raw[mz], raw[rt])])
    if samples is None:
        # xcms also writes how many peaks each sample class has: whole numbers up to npeaks.
        classes = [c for c in raw if "npeaks" in raw and pd.api.types.is_integer_dtype(raw[c])
                   and (raw[c] <= raw["npeaks"]).all()]
        samples = _sample_columns(raw, _LAYOUTS["xcms"]["known"] + classes)
    _check_columns(raw, samples)
    return _wide(raw, "xcms", samples=samples)


def read_progenesis(path, *, quantity="Normalised abundance"):
    """Read a Progenesis QI compound table (CSV). quantity: 'Normalised abundance' or 'Raw abundance'.

    The condition of each run goes to the column 'class' of obs.
    """
    raw = _load(path, header=None)
    top = next((i for i in range(2, min(len(raw), 6)) if raw.iloc[i, 0] == "Compound"), None)
    if top is None:
        raise ValueError("This does not look like a Progenesis QI compound table; no row starting with 'Compound' was "
                         "found below the rows with the kind of abundance and the condition.")
    blocks, classes, names = (raw.iloc[i].reset_index(drop=True) for i in (top - 2, top - 1, top))
    starts = list(blocks.index[blocks.notna()])
    after = classes.eq("Tags") | names.isin(["Accepted Compound ID", "Accepted Description", "Adducts", "Formula"])
    ends = starts[1:] + [2 * starts[-1] - starts[-2] if len(starts) > 1 else
                         next((j for j in after.index[after] if j > starts[0]), len(names))]
    names = names.fillna("")
    for a, b in zip(starts, ends):
        condition = classes.iloc[a:b].ffill().fillna("")
        names.iloc[a:b] = [f"{blocks[a]}\t{c}\t{n}" for c, n in zip(condition, names.iloc[a:b])]
    body = raw.iloc[top + 1:].set_axis(names.tolist(), axis=1).loc[:, names.ne("").to_numpy()].reset_index(drop=True)
    return _wide(_typed(body), "progenesis", quantity)


def read_featurecounts(path):
    """Read a featureCounts table (genes or peaks by samples)."""
    return _wide(_load(path), "featurecounts")


def _files(source, ending):
    """Files by sample name, from a folder, a list of files, one file, or a dict that gives the names.

    The sample name is what comes before the ending that the tool uses. If that leaves no distinct names, as with
    Salmon's quant.sf, the folders give the names.
    """
    if isinstance(source, dict):
        return {str(k): str(v) for k, v in source.items()}
    if not isinstance(source, (str, os.PathLike)):
        files = [str(f) for f in source]
    elif os.path.isdir(source):
        found = (os.path.join(d, n) for d, _, names in os.walk(source, followlinks=True) for n in names)
        hidden = lambda f: any(part.startswith(".") for part in Path(os.path.relpath(f, source)).parts)
        files = sorted(f for f in found if re.search(ending, f, re.I) and not hidden(f))
    else:
        files = [str(source)]
    if not files:
        raise ValueError(f"No files with the expected ending found in {source}.")
    names = [re.sub(ending, "", os.path.basename(f), flags=re.I) for f in files]
    if "" in names or len(set(names)) < len(names):
        names = [re.sub("[._-]quant$", "", Path(os.path.abspath(f)).parent.name) for f in files]
    if len(set(names)) < len(names):
        raise ValueError("The files give no distinct sample names. Supply a dict of sample names and files.")
    return dict(zip(names, files))


def _side_by_side(tables):
    """Join one table per sample. Rows that count unassigned reads go to obs."""
    first, base = next(iter(tables.items()))
    for name, t in tables.items():
        if not t.index.is_unique or len(t) != len(base) or not t.index.isin(base.index).all():
            raise ValueError(f"The files of {first} and {name} list different features. Use one annotation for all.")
    x = pd.concat(tables.values(), axis=1).rename_axis(None)
    extra = x.index.str.contains("^(?:__|N_(?:unmapped|multimapping|noFeature|ambiguous)$)")
    obs = x[extra].T.rename(columns=lambda c: c.removeprefix("__"))
    x = x[~extra]
    return _study(x, x.columns, pd.DataFrame(index=x.index), "rnaseq", obs)


def read_star(path, *, strand="unstranded"):
    """Read STAR ReadsPerGene.out.tab files: a folder, a list of files, or a dict of sample names and files.

    strand: which counts to use. 'unstranded'; 'forward' for reads on the strand of the gene, as 'yes' in htseq-count;
    or 'reverse', as for most dUTP and TruSeq stranded libraries.
    """
    columns = {"unstranded": 1, "forward": 2, "reverse": 3}
    if strand not in columns:
        raise ValueError("strand must be 'unstranded', 'forward' or 'reverse'.")
    tables, reads = {}, 0
    for name, f in _files(path, r"[._-]*ReadsPerGene\.out\.tab(\.gz)?$").items():
        t = _load(f, header=None).set_index(0)
        if t.shape[1] != 3 or "N_unmapped" not in t.index:
            raise ValueError(f"{f} does not look like STAR gene counts: it needs four columns and a row N_unmapped.")
        t = _numbers(t)
        reads = reads + t[~t.index.str.startswith("N_")].sum()
        tables[name] = t[columns[strand]].rename(name)
    other = {"forward": "reverse", "reverse": "forward"}.get(strand)
    if other and reads[columns[strand]] < reads[columns[other]] / 2:
        warnings.warn(f"Far more reads fit strand='{other}' than strand='{strand}'. Check the library kit.",
                      stacklevel=2)
    return _side_by_side(tables)


def read_htseq(path):
    """Read htseq-count output: a folder, a list of files, or a dict of sample names and files."""
    tables = {}
    for name, f in _files(path, r"[._-]?(htseq)?[._-]?(counts?)?\.(txt|tsv|tab|out|counts?)(\.gz)?$").items():
        t = _load(f, header=None).set_index(0)
        x = t.apply(pd.to_numeric, errors="coerce")
        header = len(x) > 0 and x.iloc[0].isna().all()
        x = x.iloc[int(header):]
        x = x.loc[:, x.notna().all()]  # Columns with gene names and the like are empty in the last rows.
        if not x.shape[1] or not len(x):
            raise ValueError(f"{f} does not look like htseq-count output: it needs gene names and then counts.")
        if x.shape[1] == 1:
            x.columns = [name]
        else:
            x.columns = _bare(t.iloc[0][x.columns]) if header else [f"{name}_{i + 1}" for i in range(x.shape[1])]
        tables[name] = x
    return _side_by_side(tables)


def read_salmon(path, tx2gene=None):
    """Read Salmon quant.sf files: a folder, a list of files, or a dict of sample names and files.

    tx2gene: a table or file with transcripts in the first column and genes in the second. Counts are then added up
    for each gene. Counts are rounded, because count models need whole numbers.
    """
    tables = {}
    for name, f in _files(path, r"[._-]*quant\.sf(\.gz)?$").items():
        t = _load(f)
        if not {"Name", "NumReads"} <= set(t):
            raise ValueError(f"{f} does not look like a Salmon quant.sf. Columns looked for: Name, NumReads.")
        tables[name] = t.set_index("Name")["NumReads"].rename(name)
    s = _side_by_side(tables)
    if tx2gene is not None:
        pairs = tx2gene if isinstance(tx2gene, pd.DataFrame) else _load(tx2gene, header=None)
        genes = _genes(s.matrix.columns, pairs.iloc[:, 0].astype(str), pairs.iloc[:, 1])
        x = s.matrix.T.groupby(genes, sort=False).sum().rename_axis(None).T
        s = Study(x, s.obs, pd.DataFrame(index=x.columns), s.data_type)
    s.matrix = s.matrix.round()
    return s


def _genes(transcripts, known, genes):
    """The gene of each transcript. Versions, and names after a bar, are ignored if that finds more."""
    short = lambda names: names.str.replace(r"(\.\d+)?(\|.*)?$", "", regex=True)
    best = None
    for change in (lambda names: names, short):
        table = pd.Series(genes.to_numpy(), index=change(known))
        found = change(transcripts.to_series()).map(table[~table.index.duplicated()])
        best = found if best is None or found.notna().sum() > best.notna().sum() else best
    missing = best.index[best.isna()]
    if len(missing) == len(best):
        raise ValueError(f"No transcript is in tx2gene. The files have names like {transcripts[0]}, tx2gene like "
                         f"{known.iloc[-1]}.")
    if len(missing):
        warnings.warn(f"{len(missing)} of {len(best)} transcripts are not in tx2gene and were left out, for example "
                      f"{missing[0]}.", stacklevel=3)
    return best


def _tenx(counts, cells, info, feature_type=None):
    """A Study from a sparse features-by-cells matrix."""
    kinds = list(dict.fromkeys(info["feature_type"])) if "feature_type" in info else []
    if feature_type is not None:
        if feature_type not in kinds:
            raise ValueError(f"No '{feature_type}' features. This file has: {', '.join(kinds) or 'no feature types'}.")
        keep = info["feature_type"].eq(feature_type).to_numpy()
        counts, info, kinds = counts.tocsr()[keep], info[keep], [feature_type]
    info = info.set_axis(_unique(info["id"]))
    kind = {"Peaks": "scatac", "Gene Expression": "scrna"}.get(kinds[0]) if len(kinds) == 1 else None
    x = pd.DataFrame(counts.T.toarray(), index=cells, columns=info.index)
    return Study(x, pd.DataFrame(index=x.index), info, kind)


def read_10x_h5(path, *, feature_type=None, genome=None):
    """Read a Cell Ranger matrix (.h5) for genes or peaks; needs h5py. The result is a full table, not a sparse one.

    feature_type: the assay to read from a file with several, such as 'Gene Expression' or 'Peaks'.
    genome: the genome to read from a file with several.
    """
    h5py = _module("h5py", "h5")
    from scipy.sparse import csc_matrix
    text = lambda values: [v.decode() for v in values[:]]
    with h5py.File(path) as f:
        if "matrix" in f:
            g = f["matrix"]
            info = pd.DataFrame({k: text(g["features"][k]) for k in ("id", "name", "feature_type", "genome")
                                 if k in g["features"]})
        else:  # Before Cell Ranger 3: one group for each genome.
            genomes = [k for k in f if isinstance(f[k], h5py.Group) and "gene_names" in f[k]]
            if not genomes:
                raise ValueError("This does not look like a Cell Ranger file. Groups looked for: matrix or genomes.")
            if genome is None and len(genomes) == 1:
                genome = genomes[0]
            if genome not in genomes:
                raise ValueError(f"Choose the genome to read: {', '.join(genomes)}.")
            g = f[genome]
            info = pd.DataFrame({"id": text(g["genes"]), "name": text(g["gene_names"])})
            info = info.assign(feature_type="Gene Expression", genome=genome)
        m = csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:]))
        cells = text(g["barcodes"])
    if genome is not None:
        keep = info["genome"].eq(genome).to_numpy()
        if not keep.any():
            raise ValueError(f"Choose the genome to read: {', '.join(info['genome'].unique())}.")
        m, info = m.tocsr()[keep], info[keep]
    return _tenx(m, cells, info, feature_type)


def read_10x_mtx(path, *, prefix="", feature_type=None):
    """Read a Cell Ranger or STARsolo folder with matrix.mtx, barcodes.tsv and features.tsv, genes.tsv or peaks.bed.

    prefix: the start of the file names, for folders with several samples as in many GEO records.
    feature_type: the assay to read from a folder with several, such as 'Gene Expression' or 'Peaks'.
    """
    from scipy.io import mmread
    def find(*names):
        found = [f for n in names for f in (Path(path, prefix + n), Path(path, prefix + n + ".gz")) if f.exists()]
        if not found:
            raise ValueError(f"No {' or '.join(prefix + n for n in names)} (or .gz) in {path}. If the file names start "
                             "with a sample name, give it as prefix.")
        return found[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # SciPy will return another sparse class one day.
        m = mmread(find("matrix.mtx")).tocsc()
    cells = _load(find("barcodes.tsv"), header=None)[0].tolist()
    file = find("features.tsv", "genes.tsv", "peaks.bed")
    info = _load(file, header=None)
    if "peaks.bed" in file.name:
        name = info[0] + ":" + info[1] + "-" + info[2]
        info = pd.DataFrame({"id": name, "name": name, "feature_type": "Peaks"})
    else:
        info = info.iloc[:, :3].set_axis(["id", "name", "feature_type"][:info.shape[1]], axis=1)
        info = info if "feature_type" in info else info.assign(feature_type="Gene Expression")
    if m.shape != (len(info), len(cells)):
        raise ValueError(f"The matrix has {m.shape[0]} rows and {m.shape[1]} columns, but the folder lists {len(info)} "
                         f"features and {len(cells)} cells.")
    return _tenx(m, cells, info, feature_type)


def _joined(value):
    """One value of BIOM metadata. A list, such as the ranks of a taxonomy, becomes text with '; ' between the parts."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, (list, np.ndarray)):
        return "; ".join(v for v in (str(_joined(v)) for v in value) if v)
    return value


def _biom_hdf5(path):
    h5py = _module("h5py", "h5")
    from scipy.sparse import csr_matrix
    def describe(g):
        meta = g["metadata"] if isinstance(g.get("metadata"), h5py.Group) else {}
        return pd.DataFrame({k: [_joined(v) for v in meta[k][:]] for k in meta}, index=list(map(_joined, g["ids"][:])))
    with h5py.File(path) as f:
        if "observation/matrix" not in f or "sample/ids" not in f:
            raise ValueError("This HDF5 file is not a BIOM table. It has no observation/matrix and sample/ids.")
        info, obs, m = describe(f["observation"]), describe(f["sample"]), f["observation/matrix"]
        x = csr_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=(len(info), len(obs))).toarray()
    return x, info, obs


def _biom_json(path):
    with _open(path) as f:
        d = json.load(f)
    if not {"rows", "columns", "data"} <= set(d):
        raise ValueError("This JSON file is not a BIOM table. Entries looked for: rows, columns, data.")
    info, obs = (pd.DataFrame([{k: _joined(v) for k, v in (r["metadata"] or {}).items()} for r in rows],
                              index=[str(r["id"]) for r in rows]) for rows in (d["rows"], d["columns"]))
    x = np.zeros((len(info), len(obs)))
    if d.get("matrix_type") == "dense":
        x[:] = d["data"]
    else:
        for i, j, value in d["data"]:
            x[i, j] = value
    return x, info, obs


def _biom_tsv(path):
    raw = _load(path)
    if _key(raw.columns[0]) not in ("otuid", "asvid", "featureid"):
        raise ValueError("This does not look like a BIOM table. As text it starts with a column '#OTU ID' or "
                         f"'Feature ID', not '{raw.columns[0]}'. Use read_table for other tables.")
    raw = raw.set_index(_unique(raw.iloc[:, 0])).iloc[:, 1:]
    ranks = raw.columns.map(_key).isin(["taxonomy", "taxon", "consensuslineage"])
    info = raw.loc[:, ranks].set_axis(["taxonomy"] * int(ranks.sum()), axis=1)
    x = _numbers(raw.loc[:, ~ranks])
    return x.to_numpy(), info, pd.DataFrame(index=x.columns)


def read_biom(path, *, taxonomy=None, metadata=None):
    """Read a BIOM table (HDF5 or JSON), or the TSV that biom convert makes from a QIIME 2 export.

    taxonomy: the taxonomy.tsv exported from QIIME 2. metadata: a sample table such as the QIIME 2 metadata file.
    """
    if str(path).lower().endswith((".qza", ".qzv")):
        raise ValueError("Export the QIIME 2 file first: qiime tools export --input-path table.qza --output-path out.")
    if _start(path).startswith(b"\x89HDF"):
        x, info, obs = _biom_hdf5(path)
    else:
        with _open(path) as f:
            x, info, obs = (_biom_json if f.read(100).lstrip().startswith("{") else _biom_tsv)(path)
    if taxonomy is not None:
        t = _load(taxonomy)
        if "Taxon" not in t:
            raise ValueError("This does not look like a QIIME 2 taxonomy.tsv. Columns looked for: Feature ID, Taxon.")
        t = t.set_index(t.iloc[:, 0].astype(str)).reindex(info.index)
        if t["Taxon"].isna().all():
            raise ValueError("None of the features are in the taxonomy file.")
        info = info.assign(taxonomy=t["Taxon"], **{c: t[c] for c in t if c == "Confidence"})
    s = Study(pd.DataFrame(x.T, index=obs.index, columns=info.index), obs, info, "microbiome")
    return s if metadata is None else s.with_obs(_metadata(metadata))


def read_fcs(path, *, events=None):
    """Read FCS files into one table with a row per event: a folder, a list of files, or a dict of names and files.

    Needs flowio. The file of each event goes to obs. Channels get the name of the marker where the file has one.
    Values are on the linear scale, without compensation or transformation.
    events: keep at most this many events of each file, spread evenly over the file.
    """
    flowio = _module("flowio", "fcs")
    if not hasattr(flowio.FlowData, "as_array"):
        raise ImportError("read_fcs needs flowio 1.4 or newer: pip install 'deepbatch[fcs]'.")
    parts, info, first = [], None, None
    for name, f in _files(path, r"\.(fcs|lmd)$").items():
        try:
            d = flowio.FlowData(f, ignore_offset_error=True, nextdata_offset=0)
            events_table = d.as_array()
        except Exception as exc:
            raise ValueError(f"{f} cannot be read as an FCS file: {exc}") from exc
        if int(d.text.get("nextdata") or 0):
            warnings.warn(f"{name} holds several data sets. Only the first is read.", stacklevel=2)
        channel, marker = _unique([str(c).strip() for c in d.pnn_labels]), [str(m or "").strip() for m in d.pns_labels]
        x = pd.DataFrame(events_table, columns=channel)
        use = np.arange(len(x)) if events is None or len(x) <= events else np.arange(events) * len(x) // events
        x = x.iloc[use].set_axis([f"{name}_{i + 1}" for i in use])
        if info is None:
            first, info = name, pd.DataFrame({"channel": channel, "marker": marker}, index=channel)
        if set(channel) != set(info["channel"]):
            other = sorted(set(channel) ^ set(info["channel"]))[:5]
            raise ValueError(f"Read files of one panel at a time. {name} and {first} differ in: {', '.join(other)}.")
        differ = [c for c, m in zip(channel, marker) if m != info.loc[c, "marker"]]
        if differ:
            warnings.warn(f"{name} has other marker names than {first} for {', '.join(differ[:5])}. Those of {first} "
                          "are used.", stacklevel=2)
        parts.append((name, x[info["channel"]]))
    info.index = _unique(info["marker"].where(info["marker"].ne(""), info["channel"]))
    x = pd.concat([part.set_axis(info.index, axis=1) for _, part in parts])
    file = np.repeat([name for name, _ in parts], [len(part) for _, part in parts])
    return Study(x, pd.DataFrame({"file": file}, index=x.index), info)


def merge_peaks(studies, *, names=None):
    """Put scATAC runs called with different peaks onto one shared set of regions.

    Overlapping peaks are merged across runs and their counts summed. Regions
    called in only one run are dropped, because their absence elsewhere is not
    a measured zero. Peak ids must look like 'chr1:100-200'. Counting fragments
    again on the merged regions is better when the fragment files are available.
    """
    names = [str(i + 1) for i in range(len(studies))] if names is None else [str(n) for n in names]
    if len(studies) < 2 or len(set(names)) != len(studies):
        raise ValueError("Supply at least two studies with distinct names.")
    peaks = []
    for i, s in enumerate(studies):
        part = s.matrix.columns.to_series().str.extract(r"^(.+)[:_-](\d+)[-_](\d+)$")
        if part.isna().to_numpy().any():
            raise ValueError("Peak ids must look like 'chr1:100-200'.")
        peaks.append(pd.DataFrame({"chrom": part[0].to_numpy(), "start": part[1].astype(int).to_numpy(),
                                   "end": part[2].astype(int).to_numpy(), "study": i, "col": np.arange(len(part))}))
    p = pd.concat(peaks).sort_values(["chrom", "start", "end"], ignore_index=True)
    reach = p.groupby("chrom", sort=False)["end"].cummax().groupby(p["chrom"], sort=False).shift(fill_value=-1)
    p["region"] = (p["start"] >= reach).cumsum() - 1
    region = p.groupby("region").agg(chrom=("chrom", "first"), start=("start", "min"), end=("end", "max"),
                                     runs=("study", "nunique"))
    keep = np.flatnonzero(region["runs"] == len(studies))
    if not len(keep):
        raise ValueError("The runs share no overlapping peaks. Check that they use the same genome build.")
    region = region.iloc[keep]
    label = region["chrom"] + ":" + region["start"].astype(str) + "-" + region["end"].astype(str)
    new = pd.Series(np.arange(len(keep)), index=keep)
    blocks, obs = [], []
    for i, s in enumerate(studies):
        mine = p[(p["study"] == i) & p["region"].isin(keep)]
        out = np.zeros((len(s.matrix), len(keep)))
        np.add.at(out.T, new.loc[mine["region"]].to_numpy(), s.matrix.to_numpy()[:, mine["col"]].T)
        index = names[i] + "_" + s.matrix.index.astype(str)
        blocks.append(pd.DataFrame(out, index=index, columns=label.to_numpy()))
        obs.append(s.obs.set_axis(index).assign(batch=names[i]))
    return Study(pd.concat(blocks), pd.concat(obs), region.drop(columns="runs").set_axis(label.to_numpy()), "scatac")


def from_anndata(adata, *, layer=None, data_type=None):
    """Convert an AnnData object. Sparse counts become dense, so subset large data first."""
    x = adata.X if layer is None else adata.layers[layer]
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    return Study(pd.DataFrame(x, index=adata.obs_names.astype(str), columns=adata.var_names.astype(str)),
                 adata.obs.copy(), adata.var.copy(), data_type)


def from_mudata(mdata, modality, **options):
    """Convert one modality of a MuData object."""
    if modality not in mdata.mod:
        raise ValueError(f"Unknown modality '{modality}'. Available: {', '.join(mdata.mod)}.")
    return from_anndata(mdata.mod[modality], **options)
