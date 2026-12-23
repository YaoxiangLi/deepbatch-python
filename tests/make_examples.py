"""Write the binary example files for the readers: python tests/make_examples.py tests/data/readers

The text files in that folder are written by hand. All values are invented; only the layouts follow the tools. The R
package has the same files in inst/extdata. Needs h5py, openpyxl and anndata.
"""
from pathlib import Path
import sys

from anndata import AnnData
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

out = Path(sys.argv[1])

with pd.ExcelWriter(out / "table.xlsx") as book:
    pd.DataFrame({"note": ["The values are on the next sheet."]}).to_excel(book, sheet_name="Notes", index=False)
    values = pd.DataFrame({"id": ["F1", "F2"], "S1": [1.5, np.nan], "S2": [2, 4]})
    values.to_excel(book, sheet_name="Data", index=False)

# The table of the text file, with the words that Excel exports use.
table = pd.read_csv(out / "proteome_discoverer.txt", sep="\t")
table["Master"] = table["Master"].str.replace("IsMasterProtein", "Master Protein ").str.strip()
table.to_excel(out / "proteome_discoverer.xlsx", sheet_name="Proteins", index=False)

# The matrix of the folder tenx_multiome.
with h5py.File(out / "tenx.h5", "w") as f:
    for name, v in (("data", [5, 2, 7]), ("indices", [0, 2, 1]), ("indptr", [0, 2, 3]), ("shape", [3, 2])):
        f[f"matrix/{name}"] = np.array(v)
    for name, v in (("barcodes", ["AAAC-1", "AAAG-1"]), ("features/id", ["ENSG01", "ENSG02", "chr1:100-200"]),
                    ("features/name", ["ONE", "TWO", "chr1:100-200"]), ("features/genome", ["GRCh38"] * 3),
                    ("features/feature_type", ["Gene Expression", "Gene Expression", "Peaks"])):
        f[f"matrix/{name}"] = np.array(v, "S")

# The table of table_json.biom.
with h5py.File(out / "table_hdf5.biom", "w") as f:
    f.attrs["shape"] = [2, 3]
    for axis, ids, data, indices, indptr in (("observation", ["OTU1", "OTU2"], [12., 3., 40.], [0, 2, 1], [0, 2, 3]),
                                             ("sample", ["S1", "S2", "S3"], [12., 40., 3.], [0, 1, 0], [0, 1, 2, 3])):
        f[f"{axis}/ids"] = np.array(ids, "S")
        for name, v in (("data", data), ("indices", indices), ("indptr", indptr)):
            f[f"{axis}/matrix/{name}"] = np.array(v)
    f["observation/metadata/taxonomy"] = np.array([["k__Bacteria", "p__Firmicutes", "g__Lactobacillus"],
                                                   ["k__Bacteria", "p__Bacteroidetes", ""]], "S")
    f["sample/metadata/site"] = np.array(["gut", "gut", "skin"], "S")


def write_fcs(name, channels, data):
    """A small FCS 3.0 file of 16-bit integers. channels: name, marker, log decades and offset, gain."""
    keys = {"$BEGINANALYSIS": 0, "$ENDANALYSIS": 0, "$BEGINSTEXT": 0, "$ENDSTEXT": 0, "$BYTEORD": "1,2,3,4",
            "$DATATYPE": "I", "$MODE": "L", "$NEXTDATA": 0, "$TIMESTEP": 0.1, "$PAR": len(channels), "$TOT": len(data)}
    for i, (channel, marker, log, gain) in enumerate(channels, 1):
        keys |= {f"$P{i}N": channel, f"$P{i}B": 16, f"$P{i}E": log, f"$P{i}G": gain, f"$P{i}R": 1024}
        keys |= {f"$P{i}S": marker} if marker else {}
    body = np.array(data, "<u2").tobytes()
    text = lambda start: "/".join(["", *(f"{k}/{v}" for k, v in keys.items()), f"$BEGINDATA/{start:08d}/$ENDDATA",
                                   f"{start + len(body) - 1:08d}", ""]).encode()
    start = 256 + len(text(0))
    places = "".join(f"{v:>8d}" for v in (256, start - 1, start, start + len(body) - 1, 0, 0))
    (out / name).write_bytes(("FCS3.0    " + places).ljust(256).encode() + text(start) + body)


panel = [("FSC-A", "", "0,0", 2), ("FL1-H", "CD3", "4,1", 1), ("FL2-H", "IFNγ", "4,0", 1), ("Time", "", "0,0", 1)]
write_fcs("fcs/tube_1.fcs", panel, [[100, 0, 512, 0], [200, 256, 256, 10], [300, 512, 0, 20], [400, 768, 1023, 30]])
write_fcs("fcs/tube_2.fcs", [panel[i] for i in (3, 1, 0, 2)], [[5, 512, 1000, 256], [6, 1023, 900, 0]])

cells = AnnData(csr_matrix([[5., 0.], [0., 7.], [1., 2.]]), pd.DataFrame({"batch": list("aab")}, ["c1", "c2", "c3"]),
                pd.DataFrame({"symbol": ["ONE", "TWO"]}, ["ENSG01", "ENSG02"]))
cells.layers["scaled"] = np.array([[0.5, -1.], [0., 1.], [0.25, 0.]])
cells.write_h5ad(out / "cells.h5ad")
