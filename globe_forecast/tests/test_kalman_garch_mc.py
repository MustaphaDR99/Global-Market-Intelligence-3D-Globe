"""
Unit tests for the Monte Carlo (MC) stage of HybridKalmanGarchMC

They run on the frozen New York snapshot. Refreshing the market data will not break them.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from globe_forecast.hybrid.kalman_garch_mc import HybridKalmanGarchMC
from globe_forecast.models.base import PriceSeries

FIXTURE = Path(__file__).parent / "fixtures" / "new_york_price_snapshot.csv"
WINDOW_SIZE = 756
HORIZON = 21
LEVELS = [0.05, 0.5, 0.95]

def fitted_model(multiplier: float = 1.0, seed: int = 42) -> HybridKalmanGarchMC:
    """Hybrid model fitted on New York's first training window.
    'multiplier' inflates the prices, to imitate an index with a higher level."""
    prices = pd.read_csv(FIXTURE, index_col=0, parse_dates=True)["New_York_Price"]
    model = HybridKalmanGarchMC(seed=seed)
    model.fit(PriceSeries("New_York", prices.iloc[:WINDOW_SIZE] * multiplier))
    return model


def test_forecast_before_fit_raises():
    # Asking for a forecast too early must give a clear error, not a random crash
    with pytest.raises(RuntimeError):
        HybridKalmanGarchMC().forecast(HORIZON, LEVELS)


def test_same_seed_gives_same_quantiles():
    # Same seed = same random draws, so the report's numbers can be reproduced
    first = fitted_model(seed=42).forecast(HORIZON, LEVELS)
    second = fitted_model(seed=42).forecast(HORIZON, LEVELS)
    assert first.quantiles == second.quantiles


def test_zero_shocks_give_back_the_arima_forecast(monkeypatch):
    model = fitted_model()

    # Replace the random shocks with zeros, for this test only
    def no_shocks(horizon, n_simulations, rng):
        return np.zeros((n_simulations, horizon))

    monkeypatch.setattr(model._garch_model, "simulate_shocks", no_shocks)

    # Without randomness, every path must be exactly ARIMA's own forecast
    paths = model._simulate_prices(HORIZON)
    expected = model.forecast_arima_only(HORIZON).to_numpy()
    assert paths.shape == (model._n_simulations, HORIZON)
    # Strict tolerance: ARIMA's forecast moves by under 0.001 point over 21 days,
    # so numpy's default tolerance would let a wrong centre pass
    assert np.allclose(paths, expected, rtol=0, atol=1e-8)


def test_one_shock_only_moves_the_days_after_it(monkeypatch):
    model = fitted_model()
    shock_day = 5  # column 5 = 6th day ahead

    # A single 100-point shock on one day, nothing on the others
    def one_shock(horizon, n_simulations, rng):
        shocks = np.zeros((n_simulations, horizon))
        shocks[:, shock_day] = 100.0
        return shocks

    monkeypatch.setattr(model._garch_model, "simulate_shocks", one_shock)
    centre = model.forecast_arima_only(HORIZON).to_numpy()
    effect = model._simulate_prices(HORIZON)[0] - centre

    # Days before the shock: no change at all
    assert np.allclose(effect[:shock_day], 0.0, atol=1e-8)
    # The day itself: the full 100 points
    assert effect[shock_day] == pytest.approx(100.0, abs=1e-8)
    # The day after: ARIMA(1,1,1) keeps (1 + ar + ma) of the shock
    ar, ma = model.arima_params["ar.L1"], model.arima_params["ma.L1"]
    assert effect[shock_day + 1] == pytest.approx(100.0 * (1 + ar + ma), abs=1e-6)


def test_volatility_is_in_index_points_after_rescaling():
    # Prices x20 make the residuals large enough for arch to rescale them
    model = fitted_model(multiplier=20)
    assert model._garch_model._scale != 1.0, "arch did not rescale: test proves nothing"

    # The real day-to-day size of the residuals, in index points
    typical_move = model.arima_residuals.std()

    # All three outputs must be in those same units. Forgetting "/ self._scale"
    # makes them 10 times too small, far outside the tolerance.
    assert model.garch_in_sample_volatility.mean() == pytest.approx(typical_move, rel=0.25)
    assert model.forecast_garch_volatility(HORIZON).mean() == pytest.approx(typical_move, rel=0.25)

    shocks = model._garch_model.simulate_shocks(HORIZON, 10000, np.random.default_rng(0))
    assert shocks.std() == pytest.approx(typical_move, rel=0.25)