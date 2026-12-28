import numpy as np
import pandas as pd
import pytest

from globe_forecast.hybrid.gjr_garch import GJRGarchVolatilityModel
from globe_forecast.tests.test_kalman_garch_mc import FIXTURE, HORIZON, LEVELS, WINDOW_SIZE
from globe_forecast.models.base import PriceSeries
from globe_forecast.hybrid.constant_volatility import ConstantVolatilityModel
from globe_forecast.hybrid.control_model import ControlKalmanArimaMC
from globe_forecast.hybrid.kalman_garch_mc import HybridKalmanGarchMC

def fitted(model_class):
    prices = pd.read_csv(FIXTURE, index_col=0, parse_dates=True)["New_York_Price"]
    model = model_class(seed=42)
    model.fit(PriceSeries("New_York", prices.iloc[:WINDOW_SIZE]))
    return model

def test_control_has_no_garch():
    assert isinstance(fitted(ControlKalmanArimaMC)._garch_model, ConstantVolatilityModel)
    # The hybrid must still use GARCH
    assert isinstance(fitted(HybridKalmanGarchMC)._garch_model, GJRGarchVolatilityModel)

def test_control_and_hybrid_share_the_same_arima():
    control, hybrid = fitted(ControlKalmanArimaMC), fitted(HybridKalmanGarchMC)

    pd.testing.assert_series_equal(control.arima_residuals, hybrid.arima_residuals)

    control_result = control.forecast(HORIZON, LEVELS)
    hybrid_result = hybrid.forecast(HORIZON, LEVELS)
    assert control_result.point_forecast == hybrid_result.point_forecast
    assert control_result.quantiles != hybrid_result.quantiles

def test_each_model_reports_its_own_name():
    assert fitted(ControlKalmanArimaMC).forecast(HORIZON, LEVELS).model_name == "ControlKalmanArimaMC"
    assert fitted(HybridKalmanGarchMC).forecast(HORIZON, LEVELS).model_name == "HybridKalmanGarchMC"

def test_volatility_is_the_same_every_day():
    residuals = pd.Series(np.random.default_rng(0).normal(0, 10, 1000))
    model = ConstantVolatilityModel().fit(residuals)
    assert model.estimated_sigma == pytest.approx(residuals.std())

    shocks = model.simulate_shocks(HORIZON, 10000, np.random.default_rng(1))
    assert shocks.shape == (10000, HORIZON)

    # One spread per day: day 1 and day 21 must be equally turbulent
    spread_per_day = shocks.std(axis=0)
    assert np.allclose(spread_per_day, model.estimated_sigma, rtol=0.05)

def test_constant_volatility_rejects_bad_use():
    # Simulating before fitting
    with pytest.raises(RuntimeError):
        ConstantVolatilityModel().simulate_shocks(HORIZON, 10, np.random.default_rng(0))
    # Missing values in the residuals
    with pytest.raises(ValueError):
        ConstantVolatilityModel().fit(pd.Series([1.0, np.nan, 2.0]))