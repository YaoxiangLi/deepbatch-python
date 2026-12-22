"""Readers for common omics tables. All return a Study with samples in rows."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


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


def _load(path, sheet=0, **kw):
    name = str(path).lower()
    if name.endswith((".xlsx", ".xlsm")):
        return pd.read_excel(path, sheet_name=sheet, engine="openpyxl", **kw)
    sep = "," if name.endswith((".csv", ".csv.gz")) else "\t"
    return pd.read_csv(path, sep=sep, low_memory=False, **kw)


def _unique(names):
    names = pd.Series(names).astype(str)
    n = names.groupby(names).cumcount()
    return pd.Index(np.where(n > 0, names + "_" + (n + 1).astype(str), names))


def _study(values, samples, features, data_type, obs=None, zero_missing=False):
    x = values.apply(pd.to_numeric, errors="coerce").T.astype(float)
    x.index, x.columns = pd.Index(samples).astype(str), features.index
    if not x.index.is_unique:
        raise ValueError("Sample names must be unique.")
    if zero_missing:
        x = x.where(x > 0)
    return Study(x, pd.DataFrame(index=x.index) if obs is None else obs, features, data_type)


def read_table(path, metadata=None, *, samples="columns", id_column=0, data_type=None, sheet=0):
    """Read a CSV, TSV or Excel matrix, and optionally a metadata file keyed by sample name.

    samples: whether samples are in 'columns' (features in rows) or in 'rows'.
    """
    if samples not in ("columns", "rows"):
        raise ValueError("samples must be 'columns' or 'rows'.")
    raw = _load(path, sheet)
    raw = raw.set_index(raw.columns[id_column] if isinstance(id_column, int) else id_column)
    if samples == "rows":
        raw = raw.T
    text = [c for c in raw if pd.to_numeric(raw[c], errors="coerce").notna().sum() < raw[c].notna().sum()]
    if text:
        raise ValueError(f"Non-numeric values in: {', '.join(map(str, text[:5]))}. Drop annotation columns first.")
    raw.index = _unique(raw.index)
    out = _study(raw, raw.columns, pd.DataFrame(index=raw.index), data_type)
    if metadata is not None:
        meta = _load(metadata)
        meta = meta.set_index(meta.columns[0])
        meta.index = meta.index.astype(str)
        out = out.with_obs(meta)
    return out


def read_maxquant(path, *, quantity="LFQ intensity"):
    """Read a MaxQuant proteinGroups.txt, dropping decoys, contaminants and site-only hits."""
    raw = _load(path)
    columns = [c for c in raw if c.startswith(quantity + " ")]
    if not columns:
        raise ValueError(f"No '{quantity} <sample>' columns found. Try quantity='Intensity' or 'iBAQ'.")
    drop = pd.Series(False, index=raw.index)
    for flag in ("Reverse", "Potential contaminant", "Contaminant", "Only identified by site"):
        if flag in raw:
            drop |= raw[flag].astype(str).str.strip().eq("+")
    raw = raw[~drop]
    keep = [c for c in ("Protein IDs", "Majority protein IDs", "Gene names", "Protein names") if c in raw]
    ident = raw["Majority protein IDs"] if "Majority protein IDs" in raw else raw["Protein IDs"]
    index = _unique(ident.astype(str).str.split(";").str[0])
    return _study(raw[columns].set_axis(index), [c[len(quantity) + 1:] for c in columns],
                  raw[keep].set_axis(index), "proteomics", zero_missing=True)


def read_diann(path):
    """Read a DIA-NN protein-group, gene-group or precursor matrix (report.pg_matrix.tsv)."""
    raw = _load(path)
    known = ["Protein.Group", "Protein.Ids", "Protein.Names", "Genes", "First.Protein.Description", "Proteotypic",
             "Stripped.Sequence", "Modified.Sequence", "Precursor.Charge", "Precursor.Id", "N.Sequences",
             "N.Proteotypic.Sequences"]
    info = [c for c in raw if c in known]
    if not info:
        raise ValueError("This does not look like a DIA-NN matrix; expected columns such as 'Protein.Group'.")
    key = next(c for c in ("Precursor.Id", "Protein.Group", "Genes") if c in info)
    index = _unique(raw[key])
    columns = [c for c in raw if c not in info]
    # Run columns hold file paths; keep the bare run name.
    names = [c.replace("\\", "/").rsplit("/", 1)[-1] for c in columns]
    for ext in (".raw", ".d", ".mzML", ".wiff", ".dia"):
        names = [n[:-len(ext)] if n.lower().endswith(ext.lower()) else n for n in names]
    return _study(raw[columns].set_axis(index), names, raw[info].set_axis(index), "proteomics", zero_missing=True)


def read_msdial(path):
    """Read an MS-DIAL alignment export, including sample type, run order and batch."""
    raw = _load(path, header=None, dtype=str)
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


def read_featurecounts(path):
    """Read a featureCounts table (genes or peaks by samples)."""
    raw = pd.read_csv(path, sep="\t", comment="#")
    info = ["Geneid", "Chr", "Start", "End", "Strand", "Length"]
    if not set(info) <= set(raw):
        raise ValueError("This does not look like a featureCounts table.")
    index = _unique(raw["Geneid"])
    columns = [c for c in raw if c not in info]
    names = [Path(c).name.removesuffix(".bam") for c in columns]
    return _study(raw[columns].set_axis(index), names, raw[info].set_axis(index), None)


def read_10x_h5(path):
    """Read a Cell Ranger filtered matrix (.h5) for genes or peaks; needs h5py."""
    import h5py
    from scipy.sparse import csc_matrix
    with h5py.File(path) as f:
        g = f["matrix"]
        m = csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:]))
        cells = [v.decode() for v in g["barcodes"][:]]
        info = pd.DataFrame({k: [v.decode() for v in g["features"][k][:]] for k in ("id", "name", "feature_type")
                             if k in g["features"]})
    info.index = _unique(info["id"])
    kinds = set(info.get("feature_type", []))
    kind = "scatac" if kinds == {"Peaks"} else "scrna" if kinds == {"Gene Expression"} else None
    return Study(pd.DataFrame(m.T.toarray(), index=cells, columns=info.index), pd.DataFrame(index=cells), info, kind)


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
