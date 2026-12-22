"""Python interfaces to established R and single-cell evaluation implementations."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from .model import _align, _labels, _matrix


def r_evaluation(data, batch, *, method, protected=None, blocks=None, permutations=999,
                 retain=0.6, seed=0, rscript="Rscript"):
    """Run vegan permanova/permdisp, Bioconductor pvca, or variancePartition.

    Rows are independent samples unless a valid permutation block is supplied.
    For PVCA and variancePartition, all categorical columns are random factors.
    PVCA applies upstream VSN internally and requires at least two design factors.
    """
    if method not in {"permanova", "permdisp", "pvca", "variancePartition"}:
        raise ValueError("Unknown R evaluation method.")
    values = _matrix(data)
    if not isinstance(permutations, (int, np.integer)) or permutations < 1 or not 0 < retain <= 1:
        raise ValueError("Check permutations and retain.")
    b = _labels(batch, data.index)
    if b.nunique() < 2:
        raise ValueError("Supply at least two observed batches.")
    meta = pd.DataFrame({"Batch": pd.factorize(b)[0]}, index=data.index)
    factor_names = ["Batch"]
    names = {}
    if protected is not None:
        if not isinstance(protected, pd.DataFrame) or not protected.columns.is_unique:
            raise ValueError("protected must have uniquely named columns.")
        for i, (name, col) in enumerate(_align(protected, data.index).items()):
            key = f"P{i}"
            names[key] = str(name)
            if method == "pvca" or not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
                meta[key] = pd.factorize(col)[0]
                factor_names.append(key)
            else:
                meta[key] = col.to_numpy(dtype=float)
    if method == "permdisp" and names:
        raise ValueError("PERMDISP compares unadjusted within-batch spreads; omit protected.")
    if method == "pvca" and not names:
        raise ValueError("Upstream PVCA requires a second categorical factor.")
    if blocks is not None:
        if method not in {"permanova", "permdisp"}:
            raise ValueError("Permutation blocks apply to vegan methods.")
        meta["Block"] = pd.factorize(_labels(blocks, data.index))[0]
        if meta.groupby("Block").Batch.nunique().max() < 2:
            raise ValueError("No within-block batch exchanges are possible.")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        pd.DataFrame(values).to_csv(path / "x.csv", header=False, index=False)
        meta.to_csv(path / "meta.csv", index=False)
        command = [str(rscript), "--vanilla", str(Path(__file__).with_name("evaluate.R")),
                   method, str(permutations), str(retain), str(seed), ",".join(factor_names)]
        try:
            run = subprocess.run(command, cwd=path, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise RuntimeError("Install R or pass rscript= with the Rscript executable path.") from exc
        if run.returncode:
            raise RuntimeError(run.stderr.strip() or run.stdout.strip())
        result = pd.read_csv(path / "result.csv", index_col=0)
    def translate(term):
        return ":".join(names.get(x, x) for x in str(term).split(":"))
    if method == "variancePartition":
        result.index = data.columns
        result.columns = [translate(c) for c in result.columns]
    else:
        result.index = [translate(x) for x in result.index]
    result.attrs["diagnostics"] = run.stderr.strip()
    return result


def single_cell_evaluation(adata, *, batch_key, label_key, embeddings, **options):
    """Run scib-metrics on AnnData embeddings. Forward options to Benchmarker."""
    try:
        from scib_metrics.benchmark import Benchmarker
    except ImportError as exc:
        raise ImportError("Install deepbatch[singlecell] to run scib-metrics.") from exc
    if isinstance(embeddings, str) or not embeddings:
        raise ValueError("Supply a sequence of AnnData.obsm embedding keys.")
    bench = Benchmarker(adata, batch_key=batch_key, label_key=label_key,
                        embedding_obsm_keys=list(embeddings), **options)
    bench.benchmark()
    return bench.get_results(min_max_scale=False)

