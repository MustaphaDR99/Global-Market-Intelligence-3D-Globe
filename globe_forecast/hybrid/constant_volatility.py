"""
Constant-volatility model replacement for GJRGarchVolatilityModel.

It is used only by the control model: it assumes that every day is equally turbulent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

class ConstantVolatilityModel:
    """Same normal distribution, with the same spread, for every future day"""

    def __init__(self) -> None:
        self._sigma: float| None = None

    def fit(self, residuals: pd.Series) -> "ConstantVolatilityModel":
        if residuals.isna().any():
            raise ValueError("Residuals contains NaNs")
        self._sigma = float(residuals.std())
        return self

    @property
    def estimated_sigma(self) -> float:
        """Typical daily move, in index points."""
        if self._sigma is None:
            raise RuntimeError("Call fit() before reading the volatility or simulating.")
        return self._sigma

    def simulate_shocks(self, horizon: int, n_simulations: int, rng: np.random.Generator) -> np.ndarray:
        """Does the same thing as in gjr_garch.py. However, unlike GARCH, a bad day
           has no effect on the following days."""
        return rng.normal(0.0, self.estimated_sigma, size=(n_simulations, horizon))