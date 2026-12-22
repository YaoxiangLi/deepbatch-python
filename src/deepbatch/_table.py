"""Tables of methods, and the study that every method is given."""
from dataclasses import dataclass, field
import inspect

import numpy as np
import pandas as pd

from .design import _encode
from .model import _flags, _matrix


class Methods(dict):
    """Method names with one-line titles. `run` holds the function behind each name.

    A function takes a Study and its own options as keyword arguments, and
    returns the result as an array with samples in rows.
    """

    def __init__(self):
        super().__init__()
        self.run = {}

    def add(self, name, title):
        def register(function):
            self[name], self.run[name] = title, function
            return function
        return register

    def options(self, name):
        """Options of one method with their defaults."""
        return {p.name: p.default for p in list(inspect.signature(self.run[name]).parameters.values())[1:]}

    def call(self, name, study, options):
        known = self.options(name)
        unknown = [o for o in options if o not in known]
        if unknown:
            raise TypeError(f"'{name}' has no option {', '.join(unknown)}. Its options: {', '.join(known) or 'none'}.")
        return self.run[name](study, **options)


CORRECT_METHODS, COUNT_METHODS, INTEGRATION_METHODS = Methods(), Methods(), Methods()


@dataclass
class Study:
    """Samples in rows, features in columns. What a method appends to `notes` is shown to the user."""
    data: pd.DataFrame
    obs: pd.DataFrame
    batch: pd.Series
    protected: list = field(default_factory=list)
    design: object = None
    reference: str = "reference"
    order: str = "order"
    components: int = 30
    seed: int = 0
    notes: list = field(default_factory=list)

    def __post_init__(self):
        self.x = _matrix(self.data)
        self.codes = pd.factorize(self.batch)[0]
        self.cov = self.obs[self.protected] if self.protected else None

    def references(self, method):
        """Boolean array marking the shared reference samples."""
        if self.reference not in self.obs:
            raise ValueError(f"'{method}' needs a Boolean '{self.reference}' column marking shared reference samples.")
        return _flags(self.obs, self.reference).to_numpy()

    def run_order(self, method, *, whole=False):
        """Numeric run order. whole: the method follows one sequence through all batches."""
        if self.order not in self.obs:
            raise ValueError(f"'{method}' needs a numeric run-order column named '{self.order}'.")
        order = self.obs[self.order]
        if not pd.api.types.is_numeric_dtype(order) or order.isna().any():
            raise ValueError(f"'{method}' needs a complete numeric run order in the column '{self.order}'.")
        if whole and order.duplicated().any():
            raise ValueError(f"'{method}' follows the whole run, so it needs a run order without repeats. If the order "
                             "restarts in every batch, number the samples through all batches first.")
        return order.to_numpy(float)

    def biology(self, method, mistake):
        """Model matrix of the protected covariates, for methods that look for unknown patterns."""
        if self.cov is None:
            raise ValueError(f"'{method}' needs protected covariates, so that biology is not mistaken for {mistake}.")
        return np.column_stack((np.ones(len(self.x)), _encode(self.cov)))
