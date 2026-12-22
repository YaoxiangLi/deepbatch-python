"""Paired observed and counterfactual omics measurements."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binom, nbinom
from .datasets import Dataset


@dataclass(frozen=True)
class SimulationConfig:
    scale: str = "continuous"
    effect: str = "dense"
    strength: float = 1.
    batches: int = 2
    subjects_per_batch: int = 32
    features: int = 100
    visits: int = 1
    confounding: float = 0.


@dataclass
class Simulation:
    observed: Dataset
    clean: Dataset
    affected: pd.Series
    config: SimulationConfig


def simulate(config=None, seed=0):
    c = SimulationConfig(**config) if isinstance(config, dict) else (config or SimulationConfig())
    if (c.batches < 2 or c.subjects_per_batch < 12 or c.features < 2 or c.visits < 1 or
            not 0 <= c.confounding <= 1 or not np.isfinite(c.strength) or c.strength < 0):
        raise ValueError("Invalid simulation dimensions, confounding or strength.")
    if c.effect not in ("null", "sparse", "dense", "drift", "scale", "dropout"):
        raise ValueError("Unknown effect.")
    rng = np.random.default_rng(seed)
    subjects = np.arange(c.batches * c.subjects_per_batch)
    subject = np.repeat(subjects, c.visits)
    b = subject // c.subjects_per_batch
    slot = subjects % c.subjects_per_batch
    ref = slot % 4 == 0
    probability = .5 + c.confounding * (subjects // c.subjects_per_batch / (c.batches-1) - .5)
    group = np.where(ref, "ref", np.where(rng.random(len(slot)) < probability, "case", "control"))
    order = np.concatenate([rng.permutation(c.subjects_per_batch*c.visits) for _ in range(c.batches)])
    obs = pd.DataFrame({"batch": b.astype(str), "group": group[subject],
                        "reference": ref[subject], "order": order, "subject": subject,
                        "visit": np.tile(np.arange(c.visits), len(subjects)),
                        "test": (slot[subject] % 3 == 0)})
    obs.index = pd.Index(["s"+str(i) for i in obs.index])
    f = c.features
    biological = (obs.group.eq("case").to_numpy()[:, None] * rng.normal(0, .7, f) +
                  rng.normal(0, .45, (len(subjects), f))[subject] * (~ref[subject, None]) +
                  rng.normal(0, .4, (len(obs), f)))
    affected = rng.permutation(f) < (max(1, f//20) if c.effect == "sparse" else f)
    direction = rng.choice([-1., 1.], f) * affected
    base = rng.normal(0, .6, f) + biological
    gradient = (b / (c.batches-1) - .5)[:, None]
    offset = c.strength * direction * gradient
    if c.effect == "null":
        offset = np.zeros_like(base)
    elif c.effect == "drift":
        offset = offset + c.strength * direction * (order[:, None]/(c.subjects_per_batch*c.visits-1)-.5)
    elif c.effect == "scale":
        offset = biological * np.expm1(np.clip(offset, -8, 8))
    elif c.effect == "dropout":
        offset = np.zeros_like(base)
    columns = pd.Index(["f"+str(j) for j in range(f)])
    def frame(values):
        return pd.DataFrame(values, index=obs.index, columns=columns)
    u = np.maximum(rng.random(base.shape), np.finfo(float).tiny)
    coverage = None
    if c.scale == "continuous":
        def draw(z):
            return z.copy()
    elif c.scale == "counts":
        obs["library_size"] = rng.integers(500000, 1500000, len(obs))
        def draw(z):
            mu = np.exp(np.clip(z, -12, 12)) * 12 * obs.library_size.to_numpy()[:, None]/1e6
            return nbinom.ppf(u, 6, 6/(6+mu)).astype(int)
    elif c.scale == "methylated":
        coverage = frame(rng.poisson(22, base.shape))
        def draw(z):
            return binom.ppf(u, coverage.to_numpy(), expit(z)).astype(int)
    else:
        raise ValueError("Use continuous, counts or methylated.")
    clean, observed = draw(base), draw(base + offset)
    if c.effect == "dropout":
        missing = rng.random(base.shape) < ((gradient+.5) * (-np.expm1(-c.strength)))
        if c.scale == "methylated":
            raise ValueError("Coverage dropout requires a coverage model; use counts or continuous.")
        observed[missing] = 0 if c.scale == "counts" else np.nan
    affected &= c.effect != "null" and c.strength > 0
    return Simulation(Dataset(frame(observed), obs, c.scale, coverage),
                      Dataset(frame(clean), obs.copy(), c.scale, coverage),
                      pd.Series(affected, index=columns), c)

