"""Export the public datasets set aside for bulk_benchmark.py that come as plain files.

Usage: python -I sealed_data.py RAW_DIR OUT_DIR

RAW_DIR holds, unchanged:
  sister.csv.gz, sister_samples.txt    first 20,000 sites and sample lines of GEO GSE174422
  aging.txt.gz, aging_samples.txt      first 20,000 sites and sample lines of GEO GSE40279
  bioheart/                            github.com/SydneyBioX/BioHEART_metabolomics
  quartet-met/m.zip                    OMIX002260-02 of ngdc.cncb.ac.cn
  m_MTBLS404_sacurine_v2_maf.tsv, s_MTBLS404.txt, a_MTBLS404.txt    MetaboLights MTBLS404
  multipro_dia.tsv, multipro_dda.tsv   protein tables in the search results of PRIDE PXD041421 and PXD041391
"""
import csv
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW, OUT = map(Path, sys.argv[1:3])


def save(name, x, obs):
    """x: features by samples."""
    x, obs = x.copy(), obs.copy()
    assert x.shape[1] == len(obs) and obs.batch.notna().all(), name
    x.columns = obs.index = [f"s{i}" for i in range(1, len(obs) + 1)]
    x = x[~x.index.duplicated()].astype(float)
    x = x.iloc[::max(1, len(x) // 5000)]  # The benchmark uses 2,000 features at most.
    x.to_csv(OUT / f"{name}_x.csv.gz", float_format="%.7g", compression=dict(method="gzip", compresslevel=1))
    obs.to_csv(OUT / f"{name}_obs.csv")
    print(name, x.shape, dict(obs.batch.value_counts()), {c: obs[c].nunique() for c in obs if c != "batch"})


def samples(path):
    """Characteristics of the samples in a GEO series file."""
    out = {}
    for row in csv.reader(open(RAW / path), delimiter="\t"):
        if row[0] == "!Sample_source_name_ch1":
            out["name"] = row[1:]
        elif "characteristics" in row[0]:
            out[row[1].split(":")[0]] = [v.split(": ")[-1] for v in row[1:]]
    return pd.DataFrame(out).set_index("name")


info = samples("sister_samples.txt")
x = pd.read_csv(RAW / "sister.csv.gz", index_col=0, usecols=lambda c: not c.endswith("_detp"))[info.index]
save("sister", x, pd.DataFrame({"batch": "a" + info.index.str[:7],  # Series of the array barcode.
                                "sample": [min(a, b) for a, b in zip(info.index, info.duplicate_id)]}))
info = samples("aging_samples.txt")
x = pd.read_csv(RAW / "aging.txt.gz", index_col=0, sep="\t")[info.index]
save("aging", x, pd.DataFrame({"batch": "plate" + info.plate.to_numpy(), "group": info.gender.to_numpy()}))

x = pd.read_csv(RAW / "bioheart/BioHEART_metabolomics.csv", header=None, index_col=0, dtype=str)
head, x = x.iloc[:4].T, x.iloc[4:].apply(pd.to_numeric, errors="coerce")
patient = head["sample"].str.rstrip("*")
sex = pd.read_csv(RAW / "bioheart/BioHEART_clinical_metadata.csv", dtype=str).set_index("Pat ID").Gender
pool = head.type == "QC"
group = patient.map(sex[~sex.index.duplicated()]).where(~pool, "pool")
keep = group.notna().to_numpy()
info = pd.DataFrame({"batch": "b" + head.batch, "group": group, "sample": patient, "order": head.order.astype(int),
                     "reference": pool})
save("bioheart", x.loc[:, keep].mask(x.loc[:, keep] <= 0), info[keep])

tables = {}
with zipfile.ZipFile(RAW / "quartet-met/m.zip") as z:
    for f in z.namelist():
        m = re.search(r"(U-L\d)-(\w\d)-(\d+)\.csv$", f)  # The untargeted laboratories.
        if m:
            t = pd.read_csv(io.BytesIO(z.read(f)), index_col=0).iloc[:, 0]
            t.index = t.index.str.lower().str.strip()
            tables[m.groups()] = pd.to_numeric(t[~t.index.duplicated()], errors="coerce")
common = sorted(set.intersection(*(set(t.index) for t in tables.values())) - {np.nan})
save("quartet_metabolites", pd.DataFrame({"-".join(k): t[common] for k, t in tables.items()}),
     pd.DataFrame(list(tables), columns=["batch", "group", "copy"])[["batch", "group"]])

x = pd.read_csv(RAW / "m_MTBLS404_sacurine_v2_maf.tsv", sep="\t", encoding_errors="replace")
info = pd.read_csv(RAW / "s_MTBLS404.txt", sep="\t", encoding_errors="replace").set_index("Sample Name")
x = x.set_index(x.metabolite_identification.astype(str))
who = {c: c.replace("_neg", "").removesuffix("_b2") for c in x}
x = x[[c for c in x if who[c] in info.index and "Blanc" not in c]]
info = info.loc[[who[c] for c in x]]
pool = info["Factor Value[Material type]"].eq("pool").to_numpy()
order = pd.read_csv(RAW / "a_MTBLS404.txt", sep="\t").set_index("MS Assay Name")["Factor Value[Injection order]"]
save("sacurine", x.mask(x <= 0), pd.DataFrame({
    "batch": np.where(x.columns.str.endswith("_b2"), "b2", "b1"), "sample": np.where(pool, "pool", x.columns),
    "group": np.where(pool, "pool", info["Factor Value[Gender]"]), "reference": pool,
    "order": order.loc[list(x)].astype(int).to_numpy()}))

for name, columns in (("multipro_dia", r"(CAD|N)\d.*DIA_60min_(A549|K562)_(rep\d).*_(\d+)\.d$"),
                      ("multipro_dda", r"(CAD|N)\d.*(HCC1806|HS578T)_(rep\d).*_(\d+) MaxLFQ Intensity")):
    if not (RAW / f"{name}.tsv").exists():
        print(name, "missing")
        continue
    x = pd.read_csv(RAW / f"{name}.tsv", sep="\t", index_col=0, low_memory=False)
    found = {c: re.search(columns, c) for c in x}
    found = {c: m.groups() for c, m in found.items() if m}
    save(name, x[list(found)].where(lambda v: v > 0), pd.DataFrame([dict(batch=b, group=g, sample=g + r, order=int(n))
                                                                  for b, g, r, n in found.values()]))
