"""
Wiring Kalman + ARIMA + GRJ-GARCH + Monte Carlo

Pipeline: raw prices -> Kalman filter (denoise) -> ARIMA (mean forecast)
-> GRJ-GARCH (conditional volatility) -> Monte Carlo (quantile simulation)

This stage implements the first two pipeline steps in fit(): Kalman
filtering, then ARIMA fit on the filtered series. GRJ-GARCH and Monte Carlo
are not yet implemented.
"""

from __future__ import annotations
from statsmodels.tsa.arima.model import ARIMA

import numpy as np
import pandas as pd
from globe_forecast.models.base import ForecastModel, ForecastResult, PriceSeries
from globe_forecast.hybrid.kalman_filter import KalmanLocalLevelFilter
from globe_forecast.hybrid.gjr_garch import GJRGarchVolatilityModel


class HybridKalmanGarchMC(ForecastModel):
    """Hybrid forecasting pipeline: Kalman -> ARIMA -> GRJ-GARCH -> Monte Carlo."""

    def __init__(self, arima_order: tuple[int, int, int] = (1, 1, 1)) -> None:
        self._arima_order = arima_order
        self._reset_state()

    def _reset_state(self) -> None:
        self._kalman: KalmanLocalLevelFilter | None = None
        self._raw_prices: PriceSeries | None = None  # kept for ARIMA-coefficient diagnostics
        self._filtered_prices: PriceSeries | None = None
        self._fitted_arima = None
        self._arima_residuals: pd.Series | None = None
        self._city: str | None = None
        self._origin_date = None
        self._garch_model: GJRGarchVolatilityModel | None = None

    def fit(self, train_prices: PriceSeries) -> None:
        """
        Stage 1: Kalman-filter the training window; see KalmanLocalLevelFilter docstring)
        Stage 2: fit ARIMA on the filtered series
        """
        self._reset_state()
        self._raw_prices = train_prices

        self._kalman = KalmanLocalLevelFilter()
        self._filtered_prices = self._kalman.fit_transform(train_prices)

        values_only = self._filtered_prices.prices.reset_index(drop=True)
        model = ARIMA(values_only, order=self._arima_order)
        self._fitted_arima = model.fit()
        raw_residuals = self._fitted_arima.resid.dropna()
        burn_in = self._fitted_arima.loglikelihood_burn # usually 1 for ARIMA(1,1,1)
        self._arima_residuals = raw_residuals.iloc[burn_in:]
        self._garch_model = GJRGarchVolatilityModel().fit(self._arima_residuals)

        self._city = train_prices.city
        self._origin_date = train_prices.dates.max().date()

    def forecast(self, horizon: int, quantile_levels) -> ForecastResult:
        """
        Not yet implemented: required GRJ-GARCH conditional volatility
        """
        raise NotImplementedError(
            "HybridKalmanGarchMonteCarlo.forecast() requires Monte Carlo stages, not yet implemented."
        )



    # --- Diagnostics, not part of the ForecastModel contract ---

    @property
    def estimated_kalman_q(self) -> float:
        """Kalman filter's estimated process noise variance, exposed for diagnostics."""
        return self._kalman.estimated_q

    @property
    def estimated_kalman_r(self) -> float:
        """Kalman filter's estimated measurement noise variance, exposed for diagnostics."""
        return self._kalman.estimated_r

    @property
    def arima_params(self):
        """Fitted ARIMA parameters (on the filtered series) for computing against a raw-series
           ARIMA fit on the same window
        """
        return self._fitted_arima.params

    @property
    def arima_residuals(self) -> pd.Series:
        return self._arima_residuals

    @property
    def garch_params(self) -> dict:
        return {
            "omega": self._garch_model.estimated_omega,
            "alpha": self._garch_model.estimated_alpha,
            "gamma": self._garch_model.estimated_gamma,
            "beta": self._garch_model.estimated_beta,
            "nu": self._garch_model.estimated_nu,
            "persistence": self._garch_model.persistence,
        }

    @property
    def garch_in_sample_volatility(self) -> pd.Series:
        return self._garch_model.in_sample_volatility

    def forecast_arima_only(self, horizon: int):
        """ARIMA's own point forecast over 'horizon' steps,
        before any GARCH/MC adjustment. Used to compare raw vs filtered forecats
        directly."""
        return self._fitted_arima.forecast(steps=horizon)

    def forecast_garch_volatility(self, horizon: int) -> np.ndarray:
        return self._garch_model.forecast_volatility(horizon)