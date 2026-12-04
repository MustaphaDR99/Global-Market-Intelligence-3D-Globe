from datetime import date

import pandas as pd
import pytest

from globe_forecast.evaluation.pinball_loss import pinball_loss, pooled_pinball_loss
from globe_forecast.evaluation.walk_forward import generate_origins, run_walk_forward
from globe_forecast.models.base import ForecastResult, PriceSeries
from globe_forecast.baseline.arima_mc import BaselineArimaMonteCarlo


class TestPinballLoss:
    def test_zero_loss_at_perfect_forecast(self):
        assert pinball_loss(actual=100.0, predicted_quantile=100.0, quantile_level=0.5) == 0.0

    def test_underprediction_penalised_by_quantile_level(self):
        # actual above predicted quantile -> loss scales with quantile_level
        loss = pinball_loss(actual=110.0, predicted_quantile=100.0, quantile_level=0.9)
        assert loss == pytest.approx(10.0 * 0.9)

    def test_overprediction_penalised_by_one_minus_level(self):
        loss = pinball_loss(actual=90.0, predicted_quantile=100.0, quantile_level=0.9)
        assert loss == pytest.approx(10.0 * 0.1)

    def test_pooled_requires_realised_price(self):
        result = ForecastResult(
            model_name="x", city="Test", origin_date=date(2024, 1, 1),
            horizon=5, point_forecast=100.0, quantiles={0.5: 100.0},
        )
        with pytest.raises(ValueError):
            pooled_pinball_loss([result])

    def test_pooled_empty_raises(self):
        with pytest.raises(ValueError):
            pooled_pinball_loss([])


class TestWalkForward:
    def _series(self, n=600):
        import numpy as np
        idx = pd.date_range("2022-01-01", periods=n, freq="B")
        rng = np.random.default_rng(1)
        prices = 100 * (1 + rng.normal(0.0003, 0.01, n)).cumprod()
        return PriceSeries("Test_City", pd.Series(prices, index=idx))

    def test_generate_origins_non_overlapping(self):
        ps = self._series(n=600)
        origins = generate_origins(ps, window_size=400, horizon=30)
        # consecutive origins must be exactly `horizon` trading days apart
        idx_positions = [ps.dates.get_loc(pd.Timestamp(o)) for o in origins]
        gaps = [b - a for a, b in zip(idx_positions, idx_positions[1:])]
        assert all(gap == 30 for gap in gaps)

    def test_run_walk_forward_attaches_realised_price(self):
        ps = self._series(n=600)
        model = BaselineArimaMonteCarlo(n_simulations=200)
        results = run_walk_forward(model, ps, window_size=400, horizon=30)
        assert len(results) > 0
        assert all(r.realised_price is not None for r in results)