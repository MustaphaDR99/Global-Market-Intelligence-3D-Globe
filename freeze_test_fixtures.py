# freeze_test_fixture.py — ONE-OFF. Freezes New York's price history into
# a fixture file.
import os
import pandas as pd

df = pd.read_csv("master_market_data.csv", index_col=0, parse_dates=True)
snapshot = df[["New_York_Price"]].dropna()

os.makedirs("globe_forecast/tests/fixtures", exist_ok=True)
snapshot.to_csv("globe_forecast/tests/fixtures/new_york_price_snapshot.csv")
print(f"Froze {len(snapshot)} rows -> globe_forecast/tests/fixtures/new_york_price_snapshot.csv")