"""
Walk-forward backtesting harness. Runs any ForecastModel through a series of
non-overlapping forecast origins on one city's PriceSeries, attaching the realised
price to each ForecastResult so pooled_pinball_loss() can score them.

Origins are generated from the full price series' own date index (not an external calendar),
so this is correct even when different cities have different trading calendars.
"""
from __future__ import annotations

from datetime import date
from typing import Sequence

import pandas as pd

from globe_forecast.models.base import ForecastModel, ForecastResult, PriceSeries

def generate_origins(price_series: PriceSeries, window_size: int, horizon: int) -> list[date]:
    """ Non-overlapping origins. Each step advances by exactly 'horizon',
    starting once at least 'min_train_size' observations are available."""

    dates = price_series.dates
    origins: list[date] = []
    i = window_size - 1
    while i + horizon < len(dates):
        origins.append(dates[i].date())
        i += horizon
    return origins

def run_walk_forward(
        model: ForecastModel,
        price_series: PriceSeries,
        window_size: int,
        horizon: int,
        quantile_levels: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95),
) -> list[ForecastResult]:
    """Fits `model` at each walk-forward origin and attaches the realised
       price `horizon` trading days later"""

    results: list[ForecastResult] = []
    full_dates = price_series.dates
    origins = generate_origins(price_series, window_size, horizon)

    for origin in origins:
        # ROLLING WINDOW: only the most recent 'window_size' observations
        # ending at origin
        train = price_series.as_of(origin).tail(window_size)
        model.fit(train)
        result = model.forecast(horizon, quantile_levels)

        origin_idx = full_dates.get_loc(pd.Timestamp(origin))
        realised_idx = origin_idx + horizon
        if realised_idx >= len(full_dates):
            continue  # not enough future data left to score this origin

        realised_price = float(price_series.prices.iloc[realised_idx])
        results.append(result.with_realised_price(realised_price))

    return results