# freeze_expected_values.py — ONE-OFF.
# Records BaselineArimaMonteCarlo's current output against the frozen
# snapshot as the new permanent regression anchor.
import json
import numpy as np
import pandas as pd

from globe_forecast.baseline.arima_mc import BaselineArimaMonteCarlo
from globe_forecast.models.base import PriceSeries

SNAPSHOT_PATH = "globe_forecast/tests/fixtures/new_york_price_snapshot.csv"
SEED = 42

df = pd.read_csv(SNAPSHOT_PATH, index_col=0, parse_dates=True)
prices = PriceSeries("New_York", df["New_York_Price"])

model = BaselineArimaMonteCarlo()
model.fit(prices)

np.random.seed(SEED)
result = model.forecast(horizon=30, quantile_levels=[0.05, 0.95])

expected = {"seed": SEED, "point_forecast": result.point_forecast, "quantiles": result.quantiles}
with open("globe_forecast/tests/fixtures/expected_baseline_output.json", "w") as f:
    json.dump(expected, f, indent=2)
print(json.dumps(expected, indent=2))