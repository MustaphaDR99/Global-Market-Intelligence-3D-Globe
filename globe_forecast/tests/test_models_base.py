from datetime import date

import pandas as pd
import pytest

from globe_forecast.models.base import ForecastResult, PriceSeries


def _series(n=10, start="2024-01-01"):
    idx = pd.date_range(start, periods=n, freq="D")
    return pd.Series(range(100, 100 + n), index=idx, dtype=float)


class TestPriceSeries:
    def test_valid_construction(self):
        ps = PriceSeries("London", _series())
        assert ps.city == "London"
        assert len(ps) == 10

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            PriceSeries("London", pd.Series([], dtype=float))

    def test_non_datetime_index_raises(self):
        with pytest.raises(TypeError):
            PriceSeries("London", pd.Series([1.0, 2.0]))

    def test_nan_raises(self):
        s = _series()
        s.iloc[2] = float("nan")
        with pytest.raises(ValueError):
            PriceSeries("London", s)

    def test_non_positive_raises(self):
        s = _series()
        s.iloc[0] = -1.0
        with pytest.raises(ValueError):
            PriceSeries("London", s)

    def test_unsorted_raises(self):
        s = _series()
        shuffled = s.sample(frac=1)
        with pytest.raises(ValueError):
            PriceSeries("London", shuffled)

    def test_prices_returns_copy(self):
        ps = PriceSeries("London", _series())
        copy = ps.prices
        copy.iloc[0] = 999.0
        assert ps.prices.iloc[0] != 999.0  # internal state unaffected

    def test_log_returns_length(self):
        ps = PriceSeries("London", _series(n=10))
        assert len(ps.log_returns()) == 9  # one fewer, first dropped

    def test_as_of_truncates_by_date(self):
        ps = PriceSeries("London", _series(n=10, start="2024-01-01"))
        truncated = ps.as_of(date(2024, 1, 5))
        assert truncated.dates.max().date() == date(2024, 1, 5)
        assert len(truncated) == 5

    def test_as_of_before_start_raises(self):
        ps = PriceSeries("London", _series(n=10, start="2024-01-01"))
        with pytest.raises(ValueError):
            ps.as_of(date(2023, 1, 1))

    def test_as_of_returns_new_instance(self):
        ps = PriceSeries("London", _series())
        truncated = ps.as_of(date(2024, 1, 5))
        assert truncated is not ps


class TestForecastResult:
    def test_valid_construction(self):
        fr = ForecastResult(
            model_name="baseline",
            city="London",
            origin_date=date(2024, 1, 1),
            horizon=5,
            point_forecast=100.0,
            quantiles={0.1: 90.0, 0.5: 100.0, 0.9: 110.0},
        )
        assert fr.realised_price is None

    def test_zero_horizon_raises(self):
        with pytest.raises(ValueError):
            ForecastResult(
                model_name="baseline", city="London", origin_date=date(2024, 1, 1),
                horizon=0, point_forecast=100.0, quantiles={0.5: 100.0},
            )

    def test_empty_quantiles_raises(self):
        with pytest.raises(ValueError):
            ForecastResult(
                model_name="baseline", city="London", origin_date=date(2024, 1, 1),
                horizon=5, point_forecast=100.0, quantiles={},
            )

    def test_quantile_level_out_of_range_raises(self):
        with pytest.raises(ValueError):
            ForecastResult(
                model_name="baseline", city="London", origin_date=date(2024, 1, 1),
                horizon=5, point_forecast=100.0, quantiles={1.5: 100.0},
            )

    def test_with_realised_price_returns_new_instance(self):
        fr = ForecastResult(
            model_name="baseline", city="London", origin_date=date(2024, 1, 1),
            horizon=5, point_forecast=100.0, quantiles={0.5: 100.0},
        )
        fr2 = fr.with_realised_price(103.0)
        assert fr2.realised_price == 103.0
        assert fr.realised_price is None  # original untouched — immutability