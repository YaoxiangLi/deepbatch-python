"""Second benchmark of bulk corrections, made to judge new methods.

Rules, fixed before any new dataset was scored:
- Seeds below 1000 and the sets of correction_benchmark.py are for development. The SEALED sets are only checked for
  loading, size and design until the deciding run, which uses seeds from 1000.
- Every property of a simulated study is drawn on its own. Shifts follow the noise of a feature in half of the studies
  and ignore it in the other half, because methods differ in what they assume.
- Hidden biology is part of the truth. A method that removes it makes an error.
- Planted studies are one real batch, split at random, with the shifts and the spread of the batches of another dataset.
- Errors are relative to no correction, on a log scale. A method that refuses or fails counts as no correction.
- False positives: share of features without a group difference with p < 0.05 in a t-test on the corrected values.
- Prediction: 1 - AUC for the group in a batch that the model has not seen. The correction is not told the groups.

Usage: python bulk_benchmark.py OUT.jsonl --real DIR [--sets development|sealed] [--seeds 0:200] [--planted 0:4]
       [--workers 8] [--methods a,b] [--check]

The deciding run, once and with the code of the commit that added this line:
  python bulk_benchmark.py deciding.jsonl --real DIR --sets sealed --seeds 1000:2000 --planted 0:8
         --methods none,limma,combat,shrink,drift,center_mean,center_median,zscore,quantile,eigenms,sva
Methods that suit only some data (EXTRA_METHODS) run apart, with --seeds 1000:1300 --planted 0:2, and decide nothing.
Candidates: 'shrink' as the default; test_groups() and 'drift' as options. A method for single cells was tried on the
three known sets of cell_benchmark.py and dropped, because its mean total was 0.675 against 0.688 for Harmony.
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import tempfile
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom, rankdata, t as student

import correction_benchmark as cb
import deepbatch as db
from deepbatch._shrinkage import _moderate
from deepbatch.model import fit_batch

METHODS = ["none", "limma", "combat", "shrink", "center_mean", "center_median", "zscore", "quantile", "eigenms", "sva"]
TEST_SEEDS = 40  # Invented groups for each real set. Their false positives vary a lot, because features are correlated.
# Run only where they suit the data, see suits(). Those IN_R go through competitors.R.
TOOLS = Path.home() / ".cache/deepbatch/benchmark/tools"
IN_R = ["combat_seq", "combat_ref", "harman", "mmuphin"]
EXTRA_METHODS = ["drift", "recombat", "conqur", "ratio", "qc_drift", "qc_spline", "qc_rfsc", *IN_R]
DEVELOPMENT = cb.DEVELOPMENT | cb.HELD_OUT | cb.EXTRA
# Data type, protected columns and scores. The scripts sealed_data.R and sealed_data.py say where each set comes from.
SEALED = {
    "bladder": ("microarray", ["group"], {"effect": ("Cancer", "Normal")}),
    "olf": ("microarray", [], {"replicate": True}),
    "ovarian": ("microarray", ["group"], {"effect": ("high", "low")}),
    "gfrn": (None, [], {"replicate": True}),  # RNA-seq, already on a log scale.
    "tuberculosis": ("rnaseq", ["group"], {"effect": ("PTB", "LTBI")}),
    "sister": ("methylation", [], {"replicate": True}),
    "aging": ("methylation", ["group"], {"effect": ("F", "M")}),
    "multipro_dia": ("proteomics", ["group"], {"effect": ("A549", "K562"), "replicate": True}),
    "multipro_dda": ("proteomics", ["group"], {"effect": ("HCC1806", "HS578T"), "replicate": True}),
    "quartet_metabolites": ("metabolomics", ["group"], {"effect": ("D5", "F7")}),  # Related to "quartet".
    "bioheart": ("metabolomics", ["group"], {"effect": ("F", "M"), "replicate": True, "rsd": ["Pool"]}),
    "sacurine": ("metabolomics", ["group"], {"effect": ("Female", "Male"), "rsd": ["pool"]}),
    "diabetes": ("microbiome", ["group"], {"effect": ("T2D", "control")}),
    "bowel": ("microbiome", ["group"], {"effect": ("IBD", "control")})}


def suits(method, x, obs, names):
    """Whether a method is made for this kind of data and design."""
    if method in ("combat_seq", "combat_ref"):
        return "counts" in x.attrs
    if method in ("mmuphin", "conqur"):
        return "taxa" in x.attrs
    if method == "drift":
        return "order" in obs
    if method == "harman":
        return bool(names) and not {"counts", "taxa"} & set(x.attrs)
    return method not in cb.WITH_QC or {"reference", "order"} <= set(obs)


def attempt(method, x, obs, names, plain=cb.attempt):
    """Like cb.attempt, and also for methods that run in R."""
    if method not in IN_R:
        return plain(method, x, obs, names)
    start, note = time.perf_counter(), ""
    values, back = x.to_numpy(), np.asarray
    if "counts" in x.attrs and method != "harman":  # Values are log2((count + b) / a).
        a, b = (np.array([x.attrs["counts"][s][i] for s in x.index])[:, None] for i in (0, 1))
        values = np.rint(2 ** values * a - b).clip(0)
        # The methods take the library size from the table, so all other genes are added up in one more row.
        values = np.column_stack((values, (np.rint(a[:, 0] * 1e6 - 2 * b[:, 0]) - values.sum(axis=1)).clip(0)))

        def back(y):
            return np.log2((y[:, :-1] + b) / a)
    elif method == "mmuphin":  # As for ConQuR in cb.attempt.
        values = np.rint(0.5 * np.exp(values - values.min(axis=1, keepdims=True)) - 0.5)

        def back(y):
            return cb.clr(pd.DataFrame(y)).to_numpy()
    with tempfile.TemporaryDirectory() as folder:
        values.astype(float).tofile(Path(folder) / "x")  # Sample after sample, as R expects features by samples.
        group = obs[names[0]].astype(str) if names else "all"
        info = pd.DataFrame({"batch": "b" + obs.batch.astype(str), "group": group})
        info.to_csv(Path(folder) / "obs.csv", index=False)
        script = Path(__file__).with_name("competitors.R")
        done = subprocess.run(["Rscript", script, method, folder, TOOLS], capture_output=True, text=True)
        if done.returncode == 0:
            y = pd.DataFrame(back(np.fromfile(Path(folder) / "y").reshape(values.shape)), x.index, x.columns)
        else:
            y, note = x, " ".join(done.stderr.split())[-200:]
    seconds = time.perf_counter() - start
    return y, {"method": method, "used": "none" if note else method, "note": note, "seconds": seconds}


cb.attempt = attempt


def setting(seed):
    """The design of one simulated study."""
    r = np.random.default_rng([seed, 1])

    def pick(*values):
        return values[r.integers(len(values))]
    return dict(seed=seed, scale=pick("continuous", "continuous", "counts"),
                effect=pick("null", "few", "all", "spread", "drift"), strength=pick(0.25, 0.5, 1.0, 2.0),
                units=pick("own", "raw"), batches=pick(2, 3, 4, 8), size=pick("tiny", "medium"),
                link=pick(0.0, 0.5, 0.9), features=pick(100, 500), uneven_noise=pick(0.0, 0.5, 1.0),
                hidden=pick(0.0, 0.3, 0.6),
                share=round(float(np.exp(r.uniform(np.log(0.01), np.log(0.5)))), 3), tails=pick("normal", "heavy"),
                common=pick(0.0, 0.5), missing=pick(0.0, 0.1), order_link=pick(False, False, True))


def groups(r, batch, link):
    """Cases (True) with a share that differs between batches by up to `link`; every design can be separated."""
    k = batch.max() + 1
    while True:
        lean = r.permutation(np.linspace(0, 1, k)) - 0.5
        case = r.random(len(batch)) < 0.5 + link * lean[batch]
        both = sum(len(set(case[batch == b])) == 2 for b in range(k))
        if both and min(case.sum(), (~case).sum()) >= 3:
            return case


def simulate(c):
    """Observed values, the same values without batch effects, sample information and the features that differ."""
    r = np.random.default_rng([c["seed"], 2])
    sizes = r.integers(*((3, 12) if c["size"] == "tiny" else (12, 41)), c["batches"])
    batch, n, p = np.repeat(np.arange(c["batches"]), sizes), sizes.sum(), c["features"]
    case = groups(r, batch, c["link"])
    differs = r.random(p) < 0.2
    sd = 0.5 * np.exp(r.normal(0, c["uneven_noise"], p))
    factors = r.normal(size=(n, 3)) @ (r.normal(size=(3, p)) * (r.random((3, p)) < 0.5))
    factors /= max(factors.std(), 1e-9)
    order = np.concatenate([r.permutation(m) for m in sizes])
    if c["order_link"]:  # Controls are measured first.
        order = np.concatenate([rankdata(case[batch == b] + 1e-6 * order[batch == b]) - 1 for b in range(c["batches"])])
    noise = np.sqrt(c["hidden"]) * factors + np.sqrt(1 - c["hidden"]) * r.normal(size=(n, p))
    signal = np.outer(case, r.normal(0, 1, p) * differs) + noise

    def shifts(rows):
        z = r.normal(size=(rows, p)) if c["tails"] == "normal" else r.standard_t(3, (rows, p)) / np.sqrt(3)
        return c["strength"] * (np.sqrt(1 - c["common"]) * z + np.sqrt(c["common"]) * r.normal(size=(rows, 1)))
    unit = sd if c["units"] == "own" else 0.5
    move, stretch = np.zeros((n, p)), np.ones((n, p))
    if c["effect"] != "null":
        touched = r.random(p) < c["share"] if c["effect"] == "few" else np.ones(p, bool)
        touched[r.integers(p)] = True
        move = shifts(c["batches"])[batch] * touched * unit * (0.5 if c["effect"] == "spread" else 1)
    if c["effect"] == "spread":
        stretch = np.exp(0.5 * shifts(c["batches"]).clip(-2, 2))[batch]
    if c["effect"] == "drift":
        place = order / np.maximum(1, sizes[batch] - 1)
        wave = np.sin(np.pi * (place * r.uniform(0.5, 1.5, c["batches"])[batch] + r.random(c["batches"])[batch]))
        move = move + wave[:, None] * shifts(1) * unit * (r.random(p) < 0.7)
    level = r.normal(0, 1.5, p)
    clean, observed = level + sd * signal, level + sd * signal * stretch + move
    index, columns = [f"s{i}" for i in range(n)], [f"f{i}" for i in range(p)]
    if c["scale"] == "counts":
        u, depth = np.maximum(r.random((n, p)), 1e-12), r.integers(5e5, 15e5, n)[:, None]
        clean, observed = (np.exp(z.clip(-9, 9)) * 12 * depth / 1e6 for z in (clean, observed))
        clean, observed = (np.log2(nbinom.ppf(u, 6, 6 / (6 + z)) / depth * 1e6 + 1) for z in (clean, observed))
    x, truth = pd.DataFrame(observed, index, columns), pd.DataFrame(clean, index, columns)
    if c["scale"] == "counts":
        x.attrs["counts"] = {s: (d / 1e6, d / 1e6) for s, d in zip(index, depth[:, 0])}
    if c["missing"] and c["scale"] == "continuous":  # Low values are lost more often; then as in the intensity presets.
        rank = rankdata(observed).reshape(n, p) / (n * p)
        x = x.mask(r.random((n, p)) < 2 * c["missing"] * (1 - rank))
        x = x.loc[:, (x.isna().mean() <= 0.2) & (x.nunique() > 2)]
        truth, differs = truth[x.columns].where(x.notna()), differs[[int(f[1:]) for f in x]]
        x = x.fillna(x.min() - 1)
    obs = pd.DataFrame({"batch": batch.astype(str), "group": np.where(case, "case", "control"),
                        "order": order + 100.0 * batch}, index)
    return x, truth, obs, differs


def t_test(y, case):
    """Two-sided p-values of a t-test for every feature."""
    a, b = y[case], y[~case]
    df = len(y) - 2
    s2 = (((a - a.mean(0)) ** 2).sum(0) + ((b - b.mean(0)) ** 2).sum(0)) / df
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = (a.mean(0) - b.mean(0)) / np.sqrt(s2 * (1 / len(a) + 1 / len(b)))
    return 2 * student.sf(np.abs(np.nan_to_num(stat)), df)


def group_tests(x, obs):
    """P-values of tests that use the uncorrected values and know the batches: ours, and batches as fixed effects."""
    case, codes = (obs.group == "case").to_numpy(float), pd.factorize(obs.batch)[0]
    design = np.column_stack((case, codes[:, None] == np.arange(codes.max() + 1))).astype(float)
    y, df, fixed = x.to_numpy(), len(x) - design.shape[1], np.ones(x.shape[1])
    if df > 0 and np.linalg.matrix_rank(design) == design.shape[1]:
        q, r = np.linalg.qr(design)
        noise = ((y - q @ (q.T @ y)) ** 2).sum(0) / df
        ok, back = noise > 1e-14, np.linalg.inv(r)
        steady, added = _moderate(noise[ok], df)
        stat = (back[0] @ (q.T @ y))[ok] / np.sqrt(steady * (back[0] ** 2).sum())
        fixed[ok] = 2 * student.sf(np.abs(stat), df + added)
    ours = db.test_groups(x, obs, contrast=("case", "control")).p_value.fillna(1).to_numpy()
    return {"test_groups": ours, "fixed_batches": fixed}


def auc(score, positive):
    ranks, m = rankdata(score), positive.sum()
    return (ranks[positive].sum() - m * (m + 1) / 2) / (m * (~positive).sum())


def scores(y, truth, case, differs=None):
    """Errors against the truth, where it is known, and the quality of a plain t-test."""
    y, t = y.to_numpy(), truth.to_numpy()
    seen = np.where(np.isnan(t), np.nan, y)
    gap = (seen - np.nanmean(seen, 0)) - (t - np.nanmean(t, 0))
    out = {"rmse": np.sqrt(np.nanmean(gap ** 2)), "spread": np.sqrt(np.nanmean((t - np.nanmean(t, 0)) ** 2))}
    if case is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out["effect_rmse"] = np.sqrt(np.nanmean((np.nanmean(gap[case], 0) - np.nanmean(gap[~case], 0)) ** 2))
    if differs is not None:
        p = t_test(y, case)
        out["false_positives"] = np.mean(p[~differs] < 0.05)
        if 0 < differs.sum() < len(differs):
            out |= {"power": np.mean(p[differs] < 0.05), "ranking": auc(-p, differs)}
    return {k: float(v) for k, v in out.items()}


def depths(counts):
    """What turns the values of the RNA-seq preset, log2((count + b) / a), back into counts: a and b per sample."""
    size = counts.sum(axis=1)
    b = 2 * size / size.mean()
    return dict(zip(counts.index, zip((size + 2 * b) / 1e6, b)))


def load(folder, name):
    if name not in SEALED:
        x, obs = cb.load_real(folder, name)
        if name == "seqc":
            x.attrs["counts"] = depths(pd.read_csv(Path(folder) / "heldout/seqc_x.csv.gz", index_col=0).T)
        elif name in ("crc", "digestion"):
            x.attrs["taxa"] = True
        return x, obs
    x = pd.read_csv(Path(folder) / "sealed" / f"{name}_x.csv.gz", index_col=0).T
    obs = pd.read_csv(Path(folder) / "sealed" / f"{name}_obs.csv", index_col=0, dtype={"batch": str, "group": str})
    x.columns = x.columns.astype(str)
    kind = SEALED[name][0]
    if kind == "microbiome":
        x, obs = cb.clr(x), obs.loc[x.index]
        x.attrs["taxa"] = True
    elif kind:
        ready = db.prepare(x, obs.loc[x.index], kind)
        counts = depths(x) if kind == "rnaseq" else None
        x, obs = ready.matrix, ready.obs
        if counts:
            x.attrs["counts"] = counts
    if x.shape[1] > 2000:
        x = x.iloc[:, np.sort(np.random.default_rng(0).choice(x.shape[1], 2000, replace=False))]
    return x, obs


def plant(target, donor, seed):
    """The largest batches of `target` in turn, split at random, with batch effects measured in `donor`."""
    r = np.random.default_rng([seed, zlib.crc32("|".join((target[0], donor[0])).encode())])
    (_, x, obs, names), (_, dx, dobs, dnames) = target, donor
    count = obs.batch.value_counts()
    obs = obs[obs.batch == count.index[seed % max(1, (count >= 12).sum())]]
    x, k = x.loc[obs.index], int(r.integers(2, 4))
    batch = r.permutation(np.r_[np.repeat(np.arange(k), 4), r.choice(k, len(x) - 4 * k, p=r.dirichlet(np.full(k, 3)))])
    case = None
    if names and obs.group.nunique() > 1:  # The two most common groups, if both occur in one new batch at least.
        first, second = obs.group.value_counts().index[:2]
        case = (obs.group == first).to_numpy()
        both = pd.crosstab(batch, obs.group.to_numpy())[[first, second]].min(axis=1) > 0
        case = case if both.any() else None
    fit = fit_batch(dx, dobs.batch, dobs[dnames] if dnames else None)
    resid = dx - fit.offsets.loc[dobs.batch].to_numpy()
    resid = resid - (resid.groupby([dobs[n] for n in dnames]).transform("mean") if dnames else resid.mean())
    spread = resid.groupby(dobs.batch).std()
    big = [b for b, m in dobs.batch.value_counts().items() if m >= 8]
    use = r.permutation(big)[:k]
    # Features keep the link between noise and shift: each takes the shifts of a donor feature with like rank of noise.
    place = rankdata(x.std(), method="ordinal") / x.shape[1] + r.normal(0, 0.03, x.shape[1])
    donor_order = np.argsort(fit._noise)
    pick = donor_order[(place.clip(0, 0.9999) * dx.shape[1]).astype(int)]
    ratio = (spread / np.sqrt(fit._noise)).clip(0.33, 3).fillna(1)
    move, stretch = fit.offsets.loc[use].to_numpy()[:, pick], ratio.loc[use].to_numpy()[:, pick]
    centre = x.groupby(obs.group.to_numpy()).transform("mean") if case is not None else x.mean()
    y = centre + (x - centre) * stretch[batch] + move[batch]
    group = obs.group.to_numpy() if case is not None else "all"
    info = pd.DataFrame({"batch": batch.astype(str), "group": group}, x.index)
    return y, x, info, case


def fake_groups(x, obs, names, seed):
    """Samples of one kind from several real batches, with groups that mean nothing and are uneven between batches."""
    r = np.random.default_rng([seed, 3])
    if names:
        obs = obs[obs.group == obs.group.value_counts().index[0]]
    elif "sample" in obs:
        obs = obs[obs["sample"] == obs["sample"].value_counts().index[0]]
    obs = obs[obs.batch.map(obs.batch.value_counts()) >= 4]
    if obs.batch.nunique() < 2:
        return None
    batch = pd.factorize(obs.batch)[0]
    case = np.zeros(len(obs), bool)
    for b, lean in enumerate(r.permutation(np.arange(batch.max() + 1) % 2)):
        i = np.flatnonzero(batch == b)
        case[r.permutation(i)[:max(1, round(len(i) * (0.75 if lean else 0.25)))]] = True
    return x.loc[obs.index], pd.DataFrame({"batch": obs.batch, "group": np.where(case, "case", "control")}), case


def predict(y, obs, pair):
    """1 - AUC of a ridge classifier for two groups, averaged over batches left out."""
    use = obs.group.isin(pair).to_numpy()
    y, obs = y.to_numpy()[use], obs[use]
    label, out = (obs.group == pair[0]).to_numpy(), []
    y = (y - y.mean(0)) / np.maximum(y.std(0), 1e-9)
    for b in pd.unique(obs.batch):
        test = (obs.batch == b).to_numpy()
        if min(len(set(label[test])), len(set(label[~test]))) < 2:
            continue
        a, target = y[~test], np.where(label[~test], 1 / label[~test].sum(), -1 / (~label[~test]).sum())
        gram = a @ a.T
        weight = np.linalg.solve(gram + 0.1 * np.trace(gram) / len(a) * np.eye(len(a)), target - target.mean())
        out.append(1 - auc(y[test] @ (a.T @ weight), label[test]))
    return float(np.mean(out)) if out else None


DATA = {}


def data(folder, name, sets):
    if name not in DATA:
        DATA[name] = (name, *load(folder, name), sets[name][1])
    return DATA[name]


def run(job):
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    kind, folder, chosen, methods, *what = job
    sets, rows = {"development": DEVELOPMENT, "sealed": SEALED}[chosen], []

    def add(y, note, **values):
        rows.append({**labels, **note, **values})
    if kind == "simulated":
        c = setting(what[0])
        x, truth, obs, differs = simulate(c)
        labels = {"kind": kind, **c}
        for m in [m for m in methods if suits(m, x, obs, ["group"])]:
            y, note = attempt(m, x, obs, ["group"])
            add(y, note, **scores(y, truth, (obs.group == "case").to_numpy(), differs))
        labels = {**labels, "kind": "simulated test"}
        for m, p in group_tests(x, obs).items():
            add(x, {"method": m, "note": ""}, false_positives=float(np.mean(p[~differs] < 0.05)),
                power=float(np.mean(p[differs] < 0.05)) if differs.any() else None)
    elif kind == "planted":
        target, donor, seed = what
        x, truth, obs, case = plant(data(folder, target, sets), data(folder, donor, sets), seed)
        labels = {"kind": kind, "dataset": target, "donor": donor, "seed": seed, "samples": len(x)}
        names = ["group"] if case is not None else []
        for m in [m for m in methods if suits(m, x, obs, names)]:
            y, note = attempt(m, x, obs, names)
            add(y, note, **scores(y, truth, case))
    elif kind == "real":
        name, score, detail, seed = what
        _, x, obs, protected = data(folder, name, sets)
        labels = {"kind": kind, "dataset": name, "score": score, "seed": seed}
        if score == "false_positives":
            made = fake_groups(x, obs, protected, seed)
            if made is None:
                return rows
            x, obs, case = made
        told = {"false_positives": ["group"], "predict": []}.get(score, protected)
        for m in [m for m in methods if suits(m, x, obs, told)]:
            if score == "false_positives":
                y, note = attempt(m, x, obs, told)
                add(y, note, value=float(np.mean(t_test(y.to_numpy(), case) < 0.05)))
            elif score == "predict":
                y, note = attempt(m, x, obs, told)
                add(y, note, value=predict(y, obs, detail))
            else:
                rows.append(cb.real((name, x, obs, protected, score, detail, seed, m)))
    elif kind == "real test":
        _, x, obs, protected = data(folder, what[0], sets)
        labels, made = {"kind": kind, "dataset": what[0], "seed": what[1]}, fake_groups(x, obs, protected, what[1])
        for m, p in group_tests(*made[:2]).items() if made else ():
            add(x, {"method": m, "note": ""}, value=float(np.mean(p < 0.05)))
    return rows


def jobs(a, sets, methods):
    span = [range(*map(int, s.split(":"))) for s in (a.seeds, a.planted)]
    head = (a.real, a.sets, methods)
    for name, (_, protected, wanted) in sets.items():
        for score, detail in wanted.items():
            for seed in span[1] if score == "effect" else span[1][:1]:
                yield "real", *head, name, score, detail, seed
        if "effect" in wanted:
            yield "real", *head, name, "predict", wanted["effect"], span[1][0]
        for seed in span[1]:
            yield "real", *head, name, "false_positives", None, seed
            if protected:
                yield "real", *head, name, "null", None, seed
        for seed in range(TEST_SEEDS):
            yield "real test", *head, name, seed
    fit = {n: DATA[n][2].batch.value_counts() for n in sets}
    donors = [n for n in sets if (fit[n] >= 8).sum() >= 3]
    for name in sets:
        others = [d for d in donors if d != name]
        if fit[name].max() >= 16 and others:
            for seed in span[1]:
                for i in np.random.default_rng([seed, len(name)]).permutation(len(others))[:3]:
                    yield "planted", *head, name, others[i], seed
    for seed in span[0]:
        yield "simulated", *head, seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--real", required=True)
    p.add_argument("--sets", choices=("development", "sealed"), default="development")
    p.add_argument("--seeds", default="0:200")
    p.add_argument("--planted", default="0:4", help="seeds for everything that uses real data")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--methods", default=",".join(METHODS), help=f"also available: {', '.join(EXTRA_METHODS)}")
    p.add_argument("--check", action="store_true", help="only load the sets and print their designs")
    a = p.parse_args()
    sets = {"development": DEVELOPMENT, "sealed": SEALED}[a.sets]
    for name in sets:
        _, x, obs, protected = data(a.real, name, sets)
        if a.check:
            print(name, x.shape, "batches", dict(obs.batch.value_counts()), "groups",
                  obs.group.nunique() if "group" in obs else 0)
    if a.check:
        return
    todo, start, failed = list(jobs(a, sets, a.methods.split(","))), time.monotonic(), 0
    with mp.get_context("fork").Pool(a.workers) as pool, open(a.out, "w") as f:
        for rows in pool.imap_unordered(run, todo, chunksize=4):
            f.writelines(json.dumps(r) + "\n" for r in rows)
            failed += not rows
    print(f"{len(todo)} studies, {failed} without a result, in {time.monotonic() - start:.0f} s.")


if __name__ == "__main__":
    main()
