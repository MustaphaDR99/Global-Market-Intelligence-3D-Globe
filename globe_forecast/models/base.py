"""
This is a shared abstractions for every forecasting model (baseline and hybrid).

Design intent:
- PriceSeries is the only way models touch price data, and its as_of()
  method is the single leakage guard in the whole pipeline.
- ForecastResult is the common output contact: a point forecast + quantiles,
  because polled pinball loss needs quantiles, not just a point estimate.
- ForecastModel is the ABC both BaselineArimaMonteCarlo and
  HybridKalmanGarchMonteCarlo must implement, so the backtester can run
  either one through one identical loop.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Sequence

import numpy as np
import pandas as pd


class PriceSeries:
    """
    Immutable wrapper around a single city's price history.

    Expected bugs this shall guards against:
    - Silent NaNs propagating into ARIMA/GARCH fits (raises instead)
    - Non-positive prices breaking log-returns (raises instead)
    - Unsorted or duplicate-indexed dates corrupting as_of() truncation
    """

    __slots__ = ("_city", "_prices")
    def __init__(self, city: str, prices: pd.Series) -> None:
        if prices.empty:
            raise ValueError(f"PriceSeries for {city!r} is empty.")
        if not isinstance(prices.index, pd.DatetimeIndex):
            raise TypeError(
                f"PriceSeries for {city!r} requires a DatetimeIndex, "
                f"got {type(prices.index)}."
            )
        if prices.isna().any():
            raise ValueError(f"PriceSeries for {city!r} contains NaNs.")
        if (prices <= 0).any():
            raise ValueError(f"PriceSeries for {city!r} contains non-positive prices"
                             f"(breaks log-returns)."
            )
        if not prices.index.is_monotonic_increasing or not prices.index.is_unique:
            raise ValueError(f"PriceSeries for {city!r} index is not sorted in ascending order.")

        self._city = city
        self._prices = prices.sort_index().copy()

    @property
    def city(self) -> str:
        return self._city

    @property
    def prices(self) -> pd.Series:
        return self._prices.copy() # defensive copy

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self._prices.index

    def log_returns(self) -> pd.Series:
        """Natural log-returns, first observation dropped (so no prior price)."""
        return np.log(self._prices / self._prices.shift(1)).dropna()

    def as_of(self, cutoff: date) -> "PriceSeries":
        """
        Will return a new PriceSeries containing only observations with
        date <= cutoff. This is a leakage guard as explained above: truncation is by
        calendar date, so it is correct even when indices don't share trading calendars.
        """
        cutoff_ts = pd.Timestamp(cutoff)
        truncated = self._prices[self._prices.index <=cutoff_ts]
        if truncated.empty:
            raise ValueError(
                f"as_of({cutoff}) leaves no observations for {self._city!r} "
                f"(series starts {self._prices.index.min().date()})"
            )
        return PriceSeries(self._city, truncated)

    def tail(self, n: int) -> "PriceSeries":
        """Return a new PriceSeries containing only the last n observations.
        Used to enforce a fixed-length ROLLING window (as opposed to as_of(),
        which keeps everything up to a cutoff, an expanding window)."""
        if n > len(self._prices):
            raise ValueError(
                f"tail({n}) requested but {self._city!r} only has {len(self)} observations."
            )
        return PriceSeries(self._city, self._prices.iloc[-n:])

    def __len__(self) -> int:
        return len(self._prices)

    def __repr__(self) -> str:
        return (
            f"PriceSeries(city={self._city!r}, n = {len(self)}, "
            f"range={self._prices.index.min().date()}..{self._prices.index.max().date()})"
        )

@dataclass(frozen=True)
class ForecastResult:
    """
    Common output for any ForecastModel.forecast() call.
    quantiles maps quantile level (e.g. 0.1, 0.5, 0.9) -> predicted price
    """

    model_name: str
    city: str
    origin_date: date
    horizon: int
    point_forecast: float
    quantiles: dict[float, float] = field(default_factory=dict)
    realised_price: float | None = None

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError(f"horizon must be > 0, got {self.horizon}.")
        if not self.quantiles:
            raise ValueError("quantiles must be non-empty, pinball loss needs at least one level.")
        for level in self.quantiles:
            if not (0.0 <= level <= 1.0):
                raise ValueError(f"quantile level {level} must be in [0, 1]")

    def with_realised_price(self, price: float) -> "ForecastResult":
        """Attach the realised price once it's known (for backtesting)."""
        return replace(self, realised_price=price)


class ForecastModel(ABC):
    """
    The contract both BaselineArimaMonteCarlo and HybridKalmanGarchMonteCarlo
    implement.
    """

    @abstractmethod
    def fit(self, train_prices: PriceSeries) -> None:
        """ Fit the model on a training window. Must be idempotent."""
        raise NotImplementedError

    @abstractmethod
    def forecast(self, horizon: int, quantile_levels: Sequence[float]) -> ForecastResult:
        "Produce a ForecastResult 'horizon' steps ahead, with quantiles at the requested levels."
        raise NotImplementedError

