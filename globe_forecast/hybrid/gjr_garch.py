""" Third stage of the hybrid pipeline:
Kalman -> ARIMA -> GJR-GARCH -> Monte Carlo

ARIMA has told where the price is probably headed (the mean).
It assumes the volatility never changes. However, in real markets
volatility clusters into calm and turbulent stretches and a sharp drop usually
spooks the market more than an equal-sized rise calms it down.

The input is the ARIMA's residuals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate.base import ARCHModelResult

class GJRGarchVolatilityModel:
    """
    Fits a GRJ-GARCH(1,1) model with Student-t errors to a residual
    series, and exposes the fitted parameters + a volatility forecast method."""

    def __init__(self, p: int = 1, o: int = 1, q: int = 1, dist: str = "StudentsT") -> None:
        # p = how many lagged squared shocks feed the variance equation
        # o = asymmetry lag -- o=1 turns plain GARCH
        # into GJR-GARCH
        # q = how many lagged variance estimates feed the variance equation
        self._p = p
        self._o = o
        self._q = q
        self._dist = dist
        self._fitted_model: ARCHModelResult | None = None

    def fit(self, residuals: pd.Series) -> "GRJGarchVolatilityModel":
        """
        Fit GRJ-GARCH(1,1)-t on a series of ARIMA residuals.
        """
        if residuals.isna().any():
            raise ValueError(
                "GRJGarchVolatilityModel.fit() received NaNs in the residuals"
                "series. Maybe forgot to call .dropna() on ARIMA's .resid "
                "before passing it in ?"
            )

        spec = arch_model(
            residuals,
            mean="Zero",
            vol="GARCH",
            p=self._p,
            o=self._o,
            q=self._q,
            dist=self._dist,
            rescale=True,
        )
        self._fitted_model = spec.fit(disp="off")
        return self

    def _check_fitted(self) -> None:
        if self._fitted_model is None:
            raise RuntimeError("Call fit() before reading GRJ-GARCH parameters or forecasting.")

    @property
    def estimated_omega(self) -> float:
        """ Baseline variance floor -- what volatility would be with no recent shocks."""
        self._check_fitted()
        return float(self._fitted_model.params["alpha[1]"])

    @property
    def estimated_alpha(self) -> float:
        """How much yesterday's squared shock pushes today's variance, regardless of sign."""
        self._check_fitted()
        return float(self._fitted_model.params["alpha[1]"])

    @property
    def estimated_gamma(self) -> float:
        """Extra push on variance specifically on days after a negative shock (leverage effect)."""
        self._check_fitted()
        return float(self._fitted_model.params["gamma[1]"])

    @property
    def estimated_beta(self) -> float:
        """How much of yesterday's variance estimate carries over (the model's 'memory')."""
        self._check_fitted()
        return float(self._fitted_model.params["beta[1]"])

    @property
    def estimated_nu(self) -> float:
        """Student-t degrees of freedom. Lower = fatter tails = more weight on extreme moves."""
        self._check_fitted()
        return float(self._fitted_model.params["nu"])

    @property
    def persistence(self) -> float:
        """
        alpha + beta + gamma/2
        Close to 1 = volatility shock fades slowly; well below 1 = fades fast
        """
        self._check_fitted()
        return self.estimated_alpha + self.estimated_beta + self.estimated_gamma / 2.0

    @property
    def in_sample_volatility(self) -> pd.Series:
        """
        The day-by-day fitted volatility for every day inside the
        training window -- useful for diagnostics, especially to plot
        it against the residual to see volatility clustering.
        """
        self._check_fitted()
        return self._fitted_model.conditional_volatility

    def forecast_volatility(self, horizon: int) -> np.ndarray:
        """
        Return h-step-ahead conditional volatility (std)
        as a length-'horizon' array, starting the day after the fitted data ends.
        """
        self._check_fitted()
        forecasts = self._fitted_model.forecast(horizon=horizon, reindex=False)
        # forecasts.variance has one row and 'horizon' columns (h.1 ... h.horizon)
        variance_path = forecasts.variance.iloc[-1].to_numpy()
        return np.sqrt(variance_path)

