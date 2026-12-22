"""Aligned molecular measurements, metadata and public benchmark loaders."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .assays import log_cpm, methylation_log_odds


@dataclass
class Dataset:
    matrix: pd.DataFrame
    obs: pd.DataFrame
    scale: str = "continuous"
    coverage: pd.DataFrame | None = None

    def __post_init__(self):
        if self.matrix.empty or not self.matrix.index.equals(self.obs.index):
            raise ValueError("Measurement and metadata rows must be nonempty and aligned.")
        for axis in (self.matrix.index, self.matrix.columns):
            if not axis.is_unique or axis.hasnans:
                raise ValueError("Identifiers must be unique and observed.")
        if "batch" not in self.obs or self.obs.batch.isna().any():
            raise ValueError("Every sample needs a batch.")
        if self.scale not in ("continuous", "counts", "methylated", "intensity"):
            raise ValueError("Unknown measurement scale.")
        if self.scale == "methylated" and (self.coverage is None or
                not self.coverage.index.equals(self.matrix.index) or
                not self.coverage.columns.equals(self.matrix.columns)):
            raise ValueError("Methylation requires aligned coverage.")

    def analysis(self):
        if self.scale == "counts":
            return log_cpm(self.matrix, library_size=self.obs.get("library_size"))
        if self.scale == "methylated":
            return methylation_log_odds(self.matrix, self.coverage)
        if self.scale == "intensity":
            return np.log2(self.matrix.where(self.matrix > 0))
        return self.matrix.copy()


def catalog():
    """Return accession, design, benchmark scope and availability per dataset."""
    return pd.DataFrame(json.loads(Path(__file__).with_name("catalog.json").read_text()))


def _fetch(base, entry, folder):
    name, expected = entry
    path = folder / name
    def verified(p):
        return hashlib.sha256(p.read_bytes()).hexdigest() == expected
    if path.exists() and verified(path):
        return path
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        tmp = Path(f.name)
    try:
        with urlopen(base + quote(name), timeout=90) as src, tmp.open("wb") as dest:
            shutil.copyfileobj(src, dest)
        if not verified(tmp):
            raise ValueError(f"Checksum mismatch for {name}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_dataset(name, *, cache=None, rscript="Rscript"):
    """Download pinned author-distributed files on demand and verify SHA-256."""
    manifest = json.loads(Path(__file__).with_name("sources.json").read_text())
    if name not in manifest:
        raise ValueError(f"Runnable datasets: {', '.join(manifest)}")
    folder = (Path(cache) if cache else Path.home() / ".cache" / "deepbatch") / name
    folder.mkdir(parents=True, exist_ok=True)
    files = [_fetch(base, [filename, sha], folder) for base, filename, sha in manifest[name]]
    if name == "quartet-rna":
        x = pd.read_csv(files[0], index_col=0).T
        obs = pd.read_csv(files[1]).set_index("library").loc[x.index]
        obs["group"] = obs["sample"]
        obs["reference"] = obs.group.eq("D6")
        obs["test"] = obs.rep.eq(3)
        return Dataset(x, obs)
    if name == "serrf":
        a = pd.read_excel(files[0], header=None, engine="openpyxl")
        obs = a.iloc[:4, 2:].T.copy()
        obs.columns = ["batch", "type", "order", "label"]
        obs.index = pd.Index([f"injection-{i}" for i in obs.index])
        obs["order"] = pd.to_numeric(obs["order"])
        obs["reference"] = obs.type.eq("qc")
        obs["test"] = obs.type.eq("validate")
        x = a.iloc[4:, 2:].T.astype(float)
        x.index = obs.index
        x.columns = a.iloc[4:, 0].astype(str) + "_" + a.iloc[4:, 1].astype(str)
        return Dataset(x, obs, "intensity")
    # CSV row identifiers were omitted upstream. Recover the matching gene order
    # from the authors' annotated QC objects and verify sample order and dimensions.
    with tempfile.TemporaryDirectory() as tmp:
        rcode = '''a <- commandArgs(TRUE); e <- new.env(); load(a[1], e)
        for (id in c("sce2_qc","sce8_qc")) {
          x <- e[[id]]
          g <- attr(attr(attr(x,"rowRanges"),"partitioning"),"NAMES")
          s <- attr(attr(x,"colData"),"rownames")
          writeLines(g, file.path(a[2],paste0(id,".genes")))
          writeLines(s, file.path(a[2],paste0(id,".wells")))
        }'''
        script = Path(tmp) / "axes.R"
        script.write_text(rcode)
        subprocess.run([rscript, "--vanilla", script, files[-1], tmp], check=True)
        matrices, metadata = [], []
        for i, protocol in enumerate(["celseq2", "sortseq"]):
            x = pd.read_csv(files[2*i]).T
            obs = pd.read_csv(files[2*i+1]).set_index("cell_name").loc[x.index]
            candidates = []
            for obj in ("sce2_qc", "sce8_qc"):
                if (Path(tmp) / (obj + ".wells")).read_text().splitlines() == list(x.index):
                    candidates.append((Path(tmp) / (obj + ".genes")).read_text().splitlines())
            if len(candidates) != 1 or len(candidates[0]) != x.shape[1]:
                raise ValueError("Annotated CellBench axes disagree with CSV files.")
            x.columns = candidates[0]
            obs["library_size"] = x.sum(axis=1)
            obs["batch"] = protocol
            obs["group"] = obs.mix.astype(str)
            obs["reference"] = False
            obs["test"] = obs.groupby(["mix", "mRNA_amount"]).cumcount() % 3 == 0
            x.index = obs.index = protocol + "_" + obs.index
            matrices.append(x)
            metadata.append(obs)
    return Dataset(pd.concat(matrices, join="inner"), pd.concat(metadata), "counts")

