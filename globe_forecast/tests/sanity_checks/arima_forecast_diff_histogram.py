"""
Frequency-polygon histogram of ARIMA forecast differences (raw vs.
Kalman-filtered), as % of the raw forecast, overlaid for all 5 cities.

NOTE: only 21 values per city, and the forecast plateaus by day ~3-7, so expect a tight spike per city with a few early-day
outliers.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

from globe_forecast.data.loader import MasterDataLoader
from globe_forecast.models.base import PriceSeries
from globe_forecast.hybrid.kalman_garch_mc import HybridKalmanGarchMC

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = PROJECT_ROOT / "master_market_data.csv"

CITIES = ["New_York", "London", "Frankfurt", "Tokyo", "Paris"]
WINDOW_SIZE = 756
HORIZON = 21
ARIMA_ORDER = (1, 1, 1)


def compute_pct_diffs(loader, city):
    full_series = loader.load_city(city)
    first_window_prices = full_series.prices.iloc[:WINDOW_SIZE]
    train_prices = PriceSeries(city=city, prices=first_window_prices)

    raw_values = train_prices.prices.reset_index(drop=True)
    raw_fitted = ARIMA(raw_values, order=ARIMA_ORDER).fit()
    raw_forecast = raw_fitted.forecast(steps=HORIZON)

    hybrid = HybridKalmanGarchMC(arima_order=ARIMA_ORDER)
    hybrid.fit(train_prices)
    filtered_forecast = hybrid.forecast_arima_only(HORIZON)

    return [
        ((f - r) / r * 100) if r != 0 else float("nan")
        for r, f in zip(raw_forecast, filtered_forecast)
    ]


def main() -> None:
    loader = MasterDataLoader(str(CSV_PATH))
    days = range(1, HORIZON + 1)

    fig, ax = plt.subplots(figsize=(12, 7))
    for city in CITIES:
        pct_diffs = compute_pct_diffs(loader, city)
        ax.plot(days, pct_diffs, marker='o', markersize=4, label=city)

    ax.set_title("ARIMA forecast difference (raw vs. Kalman-filtered), % of raw forecast, by day ahead")
    ax.set_xlabel("Day ahead")
    ax.set_ylabel("% difference")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()