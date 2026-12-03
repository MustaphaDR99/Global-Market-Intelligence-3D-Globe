import pandas as pd
import pytest

from globe_forecast.baseline.arima_mc import BaselineArimaMonteCarlo
from globe_forecast.models.base import PriceSeries


def _series(n=200, start="2024-01-01"):
    idx = pd.date_range(start, periods=n, freq="B")
    # mild upward drift with noise — ARIMA needs variance
    import numpy as np
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0003, 0.01, n)
    prices = 100 * (1 + returns).cumprod()
    return pd.Series(prices, index=idx)


class TestBaselineArimaMonteCarlo:
    def test_forecast_before_fit_raises(self):
        model = BaselineArimaMonteCarlo()
        with pytest.raises(RuntimeError):
            model.forecast(horizon=5, quantile_levels=[0.5])

    def test_fit_then_forecast_returns_valid_result(self):
        ps = PriceSeries("Test_City", _series())
        model = BaselineArimaMonteCarlo(n_simulations=500)
        model.fit(ps)
        result = model.forecast(horizon=10, quantile_levels=[0.1, 0.5, 0.9])
        assert result.city == "Test_City"
        assert result.horizon == 10
        assert set(result.quantiles) == {0.1, 0.5, 0.9}
        assert result.quantiles[0.1] < result.quantiles[0.9]  # sane ordering

    def test_refit_resets_state(self):
        ps1 = PriceSeries("City_A", _series(start="2024-01-01"))
        ps2 = PriceSeries("City_B", _series(start="2025-01-01"))
        model = BaselineArimaMonteCarlo()
        model.fit(ps1)
        model.fit(ps2)  # must not leak City_A's fitted ARIMA/stats
        result = model.forecast(horizon=5, quantile_levels=[0.5])
        assert result.city == "City_B"

    def test_origin_date_matches_training_window_end(self):
        ps = PriceSeries("Test_City", _series())
        model = BaselineArimaMonteCarlo()
        model.fit(ps)
        result = model.forecast(horizon=5, quantile_levels=[0.5])
        assert result.origin_date == ps.dates.max().date()