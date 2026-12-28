"""
Wiring Kalman + ARIMA + GRJ-GARCH + Monte Carlo

Pipeline: raw prices -> Kalman filter (denoise) -> ARIMA (mean forecast)
-> GRJ-GARCH (conditional volatility) -> Monte Carlo (quantile simulation)

This stage implements the first two pipeline steps in fit(): Kalman
filtering, then ARIMA fit on the filtered series.
"""

from __future__ import annotations
from statsmodels.tsa.arima.model import ARIMA

import numpy as np
import pandas as pd

from globe_forecast.hybrid.constant_volatility import ConstantVolatilityModel
from globe_forecast.models.base import ForecastModel, ForecastResult, PriceSeries
from globe_forecast.hybrid.kalman_filter import KalmanLocalLevelFilter
from globe_forecast.hybrid.gjr_garch import GJRGarchVolatilityModel


class HybridKalmanGarchMC(ForecastModel):
    """Hybrid forecasting pipeline: Kalman -> ARIMA -> GRJ-GARCH -> Monte Carlo."""

    def __init__(self,
                 arima_order: tuple[int, int, int] = (1, 1, 1),
                 n_simulations: int = 10000,
                 seed: int | None = None,
    ) -> None:
        self._arima_order = arima_order
        self._n_simulations = n_simulations
        self._rng = np.random.default_rng(seed)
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

    def _build_volatility_model(self):
        """The volatility stage. The control model overrides only this method."""
        return GJRGarchVolatilityModel()

    def fit(self, train_prices: PriceSeries) -> None:
        """
        Stage 1: Kalman-filter the training window; see KalmanLocalLevelFilter docstring
        Stage 2: fit ARIMA on the filtered series
        Stage 3: fit GJR-GARCH on ARIMA's residuals after removing the burn-in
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
        self._garch_model = self._build_volatility_model().fit(self._arima_residuals)

        self._city = train_prices.city
        self._origin_date = train_prices.dates.max().date()


    def _simulate_prices(self, horizon: int) -> np.ndarray:
        """
        Simulated price paths, shape is (n_simulations, horizon).
        Column 0 = 1 day ahead, last column = 'horizon' days ahead
        """
        # Where ARIMA expects the price to be on each future day
        centre = self._fitted_arima.forecast(steps=horizon).to_numpy()

        # The daily shocks is random, sized by GJR-GARCH
        shocks = self._garch_model.simulate_shocks(horizon,
                                                    self._n_simulations, self._rng)
        # ripple[k] = how much a 1-point shock still moves the price k days later,
        # accorded to the fitted ARIMA
        ripple = np.asarray(self._fitted_arima.impulse_responses(steps=horizon - 1)).ravel()

        paths = np.empty_like(shocks)
        for day in range(horizon):
            # Price = ARIMA centre + every shock so far, each times its ripple.
            paths[:, day] = centre[day] + shocks[:, : day + 1] @ ripple[day::-1]
        return paths

    def forecast(self, horizon: int, quantile_levels) -> ForecastResult:
        """ Runs the Monte Carlo simulation and returns the quantiles. """
        if self._fitted_arima is None or self._garch_model is None:
            raise RuntimeError("forecast() called before fit().")

        point_forecast = float(self._fitted_arima.forecast(steps=horizon).iloc[-1])
        final_prices = self._simulate_prices(horizon)[:, -1]
        quantiles = {
            level: float(np.percentile(final_prices, level * 100))
            for level in quantile_levels
        }

        return ForecastResult(
            model_name=type(self).__name__,
            city=self._city,
            origin_date=self._origin_date,
            horizon=horizon,
            point_forecast=point_forecast,
            quantiles=quantiles,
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
        before any GARCH/MC adjustment. Used to compare raw vs filtered forecast
        directly."""
        return self._fitted_arima.forecast(steps=horizon)

    def forecast_garch_volatility(self, horizon: int) -> np.ndarray:
        return self._garch_model.forecast_volatility(horizon)