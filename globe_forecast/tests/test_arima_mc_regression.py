import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from globe_forecast.baseline.arima_mc import BaselineArimaMonteCarlo
from globe_forecast.models.base import PriceSeries

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOT_PATH = FIXTURES / "new_york_price_snapshot.csv"
EXPECTED_PATH = FIXTURES / "expected_baseline_output.json"


@pytest.mark.skipif(
    not (SNAPSHOT_PATH.exists() and EXPECTED_PATH.exists()),
    reason="Run freeze_test_fixture.py and freeze_expected_values.py first.",
)
def test_baseline_matches_frozen_expected_output():
    with open(EXPECTED_PATH) as f:
        expected = json.load(f)

    df = pd.read_csv(SNAPSHOT_PATH, index_col=0, parse_dates=True)
    prices = PriceSeries("New_York", df["New_York_Price"])

    model = BaselineArimaMonteCarlo()
    model.fit(prices)

    np.random.seed(expected["seed"])
    result = model.forecast(horizon=30, quantile_levels=[0.05, 0.95])

    assert result.point_forecast == pytest.approx(expected["point_forecast"], rel=1e-6)
    for level, value in expected["quantiles"].items():
        assert result.quantiles[float(level)] == pytest.approx(value, rel=1e-6)