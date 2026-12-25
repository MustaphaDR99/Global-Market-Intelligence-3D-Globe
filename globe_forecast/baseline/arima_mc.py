"""
Baseline model: ARIMA(1,1,1) for the point-forecast trend, Geometric
Brownian Motion Monte Carlo for the quantile spread.

GBM drift/volatility/starting price are computed from the TRAINING WINDOW ONLY
(via PriceSeries.log_returns()), not from a static full-history otherwise would lead to look-ahead bias.

Expected behaviour: ARIMA(1,1,1) on near-random-walk price data flatlines
within ~15-20 steps (see golden reference - New York's forecast converges to
within 1e-16 by day 15).
"""

from __future__ import annotations

from datetime import date
from typing import Sequence

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from globe_forecast.models.base import ForecastModel, ForecastResult, PriceSeries

class BaselineArimaMonteCarlo(ForecastModel):
    def __init__(
            self,
            arima_order: tuple[int, int, int] = (1, 1, 1),
            n_simulations: int = 10000,
    ) -> None:
        self._arima_order = arima_order
        self._n_simulations = n_simulations
        self._reset_state()

    def _reset_state(self) -> None:
        # fit() can never leak a previous window's state
        # cannot call fit() a second time (once per walk-forward origin) without resetting first
        self._fitted_arima = None
        self._city: str | None = None
        self._origin_date: date | None = None
        self._s0: float | None = None
        self._mu_daily: float | None = None
        self._sigma_daily: float | None = None

    def fit(self, train_prices: PriceSeries) -> None:
        self._reset_state()

        prices = train_prices.prices
        # ARIMA stage: fit on raw price levels
        values_only = prices.reset_index(drop=True)
        model = ARIMA(values_only, order=self._arima_order)
        self._fitted_arima = model.fit()

        # GBM stats stage: training-window-only log-returns
        # Mathematically identical to Annual_Return/252 == mean(log_returns) round trip
        # Here scoped to train_prices instead of the whole file.
        log_returns = train_prices.log_returns()
        self._mu_daily = float(log_returns.mean())
        self._sigma_daily = float(log_returns.std())
        self._s0 = float(prices.iloc[-1])

        self._city = train_prices.city
        self._origin_date = train_prices.dates.max().date()


    def _simulate_gbm(self, horizon: int) -> np.ndarray:
        """ Shared GBM simulation grid, used by both forecast() and monte_carlo_summary()
        (it is richer in output for the live globe) so the simulation logic exists in exactly one place."""
        sims = self._n_simulations
        paths = np.zeros((horizon + 1, sims))
        paths[0] = self._s0
        # Loop through each day and applies the Geometric Brownian Motion formula
        for t in range(1, horizon + 1):
            z = np.random.standard_normal(sims)
            paths[t] = paths[t - 1] * np.exp(
                (self._mu_daily - 0.5 * self._sigma_daily ** 2) + self._sigma_daily * z
            )
        return paths

    def forecast(self, horizon: int, quantile_levels: Sequence[float]) -> ForecastResult:
        if self._fitted_arima is None:
            raise RuntimeError("forecast() called before fit().")

        arima_forecast = self._fitted_arima.forecast(steps=horizon)
        point_forecast = float(arima_forecast.iloc[horizon - 1])

        final_prices = self._simulate_gbm(horizon)[-1]
        quantiles = {
            level: float(np.percentile(final_prices, level * 100))
            for level in quantile_levels
        }

        return ForecastResult(
            model_name="BaselineArimaMonteCarlo",
            city=self._city,
            origin_date=self._origin_date,
            horizon=horizon,
            point_forecast=point_forecast,
            quantiles=quantiles,
        )

    def arima_forecast_path(self, horizon: int) -> "pd.Series":
        """Full day-by-day ARIMA forecast"""
        if self._fitted_arima is None:
            raise RuntimeError("arima_forecast_path() called before fit().")
        return self._fitted_arima.forecast(steps=horizon)

    def monte_carlo_summary(self, horizon: int) -> dict:
        """MC summary matching predictions.py's original output keys exactly
        - mean/5th/95th/probability-of-profit"""
        if self._fitted_arima is None:
            raise RuntimeError("monte_carlo_summary() called before fit().")
        # Analyze the final day across all 10,000 simulations
        final_prices = self._simulate_gbm(horizon)[-1]
        return {
            "Starting Price": self._s0,
            "Expected Mean Price": float(np.mean(final_prices)),
            "Worst Case (5th Pct)": float(np.percentile(final_prices, 5)),
            "Best Case (95th Pct)": float(np.percentile(final_prices, 95)),
            "Probability of Profit": float(np.mean(final_prices > self._s0)),
        }