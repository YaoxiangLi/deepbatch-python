"""Calibration-only estimation and frozen transforms for known batches."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .model import fit_batch, _matrix, _align

METHODS = ("identity", "additive", "reference", "combat", "qc_drift")


def _covariates(obs, names, levels):
    cov = obs[list(names)].copy()
    if cov.isna().any().any():
        raise ValueError("Missing protected covariates.")
    for name, categories in levels.items():
        if not cov[name].isin(categories).all():
            raise ValueError(f"Unseen protected level in {name}.")
        cov[name] = pd.Categorical(cov[name], categories=categories)
    return pd.get_dummies(cov, drop_first=True, dtype=float).to_numpy() if names else np.empty((len(obs), 0))


@dataclass
class Correction:
    method: str
    columns: pd.Index
    batches: pd.Index
    state: dict

    def transform(self, matrix, obs):
        y = _matrix(matrix)
        obs = _align(obs[["batch", *self.state.get("names", ()),
                          *(["order"] if self.method == "qc_drift" else [])]], matrix.index)
        if not matrix.columns.equals(self.columns) or not obs.batch.isin(self.batches).all():
            raise ValueError("Transform requires matching features and calibrated batches.")
        s = self.state
        code = self.batches.get_indexer(obs.batch)
        if self.method in ("additive", "reference"):
            y = y - s["offset"][code]
        elif self.method == "combat":
            cov = _covariates(obs, s["names"], s["levels"])
            mean = s["grand"] + cov @ s["coef"]
            y = ((y - mean) / s["sd"] - s["gamma"][code]) / np.sqrt(s["delta"][code]) * s["sd"] + mean
        elif self.method == "qc_drift":
            y = y.copy()
            for batch, part in obs.groupby("batch", observed=True):
                t = part.order.to_numpy(float)
                if not np.isfinite(t).all():
                    raise ValueError("Run order must be finite.")
                grid, curve = s["curves"][batch]
                # Clamp beyond the calibrated injection range.
                i = np.clip(np.searchsorted(grid, t), 1, len(grid)-1)
                w = np.clip((t-grid[i-1])/(grid[i]-grid[i-1]), 0, 1)[:, None]
                y[obs.index.get_indexer(part.index)] -= (1-w)*curve[i-1]+w*curve[i]-s["target"]
        return pd.DataFrame(y, index=matrix.index, columns=self.columns)


def fit_correction(matrix, obs, method="additive", *, protected=()):
    """Fit on a finite analysis-scale calibration matrix; obs is sample-indexed."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}.")
    y = _matrix(matrix)
    required = ["batch"]
    if method in ("additive", "combat"):
        required.extend(protected)
    if method in ("reference", "qc_drift"):
        required.append("reference")
    if method == "qc_drift":
        required.append("order")
    if set(required) - set(obs):
        raise ValueError("Missing calibration metadata: " + str(set(required)-set(obs)))
    obs = _align(obs[required], matrix.index)
    batches = pd.Index(obs.batch.unique())
    s = {}
    if method == "additive":
        s["offset"] = fit_batch(matrix, obs.batch, obs[list(protected)] if protected else None).offsets.loc[batches].to_numpy()
    elif method in ("reference", "qc_drift"):
        if not pd.api.types.is_bool_dtype(obs.reference):
            raise ValueError("reference must be a Boolean common-material indicator.")
        ref = matrix.loc[obs.reference]
        means = ref.groupby(obs.batch, observed=True).mean().reindex(batches)
        if means.isna().any().any():
            raise ValueError("Common reference required in every batch.")
        s["offset"] = (means - means.mean()).to_numpy()
        if method == "qc_drift":
            s.update(curves={}, target=means.mean().to_numpy())
            for b in batches:
                sub = ref.loc[obs.batch[ref.index].eq(b)]
                curve = sub.groupby(obs.order.loc[sub.index], sort=True).mean()
                grid = curve.index.to_numpy(float)
                if len(grid) < 4 or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0):
                    raise ValueError("Need four distinct numeric QC run orders per batch.")
                smooth = []
                for t in grid:
                    distance = abs(grid-t)
                    radius = np.partition(distance, max(3, len(grid)//2))[max(3, len(grid)//2)]
                    w = np.maximum(0, 1-(distance/radius)**3)**3
                    design = np.column_stack((np.ones(len(grid)), grid-t))
                    smooth.append(np.linalg.lstsq(design*np.sqrt(w[:, None]),
                                  curve.to_numpy()*np.sqrt(w[:, None]), rcond=None)[0][0])
                s["curves"][b] = (grid, np.asarray(smooth))
    elif method == "combat":
        names = tuple(protected)
        levels = {k: list(pd.unique(obs[k])) for k in names if not pd.api.types.is_numeric_dtype(obs[k])}
        cov = _covariates(obs, names, levels)
        code = batches.get_indexer(obs.batch)
        design = np.column_stack((np.eye(len(batches))[code], cov))
        n = np.bincount(code)
        if len(n)<2 or min(n)<2 or np.linalg.matrix_rank(design)<design.shape[1]:
            raise ValueError("ComBat requires replicated batches and an identifiable design.")
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        grand = np.average(coef[:len(n)], axis=0, weights=n)
        sd = np.sqrt(np.mean((y-design@coef)**2, axis=0))
        keep = np.logical_and.reduce([np.ptp(y[code==i], axis=0)>0 for i in range(len(n))]) & (sd>0)
        if keep.sum()<2:
            raise ValueError("Too few variable features for empirical Bayes priors.")
        sd[~keep] = 1
        z = ((y-grand-cov@coef[len(n):])/sd)[:, keep]
        gamma = np.zeros((len(n), y.shape[1]))
        delta = np.ones_like(gamma)
        for i, size in enumerate(n):
            rows = z[code==i]
            g, d = rows.mean(axis=0), rows.var(axis=0, ddof=1)
            gm, gv, dm, dv = g.mean(), g.var(ddof=1), d.mean(), d.var(ddof=1)
            if min(gv, dv, dm)<=0:
                raise ValueError("Degenerate empirical Bayes prior.")
            a, b = 2+dm**2/dv, dm*(1+dm**2/dv)
            gs, ds = g, d
            for _ in range(1000):
                ng = (gv*size*g+ds*gm)/(gv*size+ds)
                nd = (.5*((rows-ng)**2).sum(axis=0)+b)/(size/2+a-1)
                change = max(np.max(abs(ng-gs)/np.maximum(abs(gs), 1e-12)),
                             np.max(abs(nd-ds)/np.maximum(ds, 1e-12)))
                gs, ds = ng, nd
                if change < 1e-5:
                    break
            else:
                raise ValueError("ComBat posterior iteration failed to converge.")
            gamma[i, keep], delta[i, keep] = gs, ds
        s.update(grand=grand, coef=coef[len(n):], sd=sd, delta=delta, gamma=gamma, names=names, levels=levels)
    return Correction(method, matrix.columns.copy(), batches, s)

