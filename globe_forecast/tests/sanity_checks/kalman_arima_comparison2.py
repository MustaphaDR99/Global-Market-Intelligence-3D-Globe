"""
Compare ARIMA(1,1,1) point forecasts between the raw-price fit and the
Kalman-filtered fit, over the real pipeline horizon (21 trading days).
Direct test of AR/MA-cancellation observation.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

from globe_forecast.data.loader import MasterDataLoader
from globe_forecast.models.base import PriceSeries
from globe_forecast.hybrid.kalman_garch_mc import HybridKalmanGarchMC

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = PROJECT_ROOT / "master_market_data.csv"

CITY = "Tokyo" # Can be changed to another index
WINDOW_SIZE = 756
HORIZON = 21
ARIMA_ORDER = (1, 1, 1)

def main() -> None:
    loader = MasterDataLoader(str(CSV_PATH))
    full_series = loader.load_city(CITY)
    first_window_prices = full_series.prices.iloc[:WINDOW_SIZE]
    train_prices = PriceSeries(city=CITY, prices=first_window_prices)

    # Raw ARIMA fit + forecast
    raw_values = train_prices.prices.reset_index(drop=True)
    raw_fitted = ARIMA(raw_values, order=ARIMA_ORDER).fit()
    raw_forecast = raw_fitted.forecast(steps=HORIZON)

    # Hybrid (Kalman-filtered) ARIMA fit + forecast
    hybrid = HybridKalmanGarchMC(arima_order=ARIMA_ORDER)
    hybrid.fit(train_prices)
    filtered_forecast = hybrid.forecast_arima_only(HORIZON)

    print(f"City; {CITY}, window size: {WINDOW_SIZE}, horizon: {HORIZON} days")
    print(f"{'Day':<5}{'Raw forecast':>15}{'Filtered forecast':>20}{'Abs diff':>12}{'% diff':>10}")
    diffs = []
    for day, (raw_val, filt_val) in enumerate(zip(raw_forecast, filtered_forecast), start=1):
        abs_diff = filt_val - raw_val
        diffs.append(abs(abs_diff))
        pct_diff = (abs_diff / raw_val * 100) if raw_val != 0 else float("nan")
        print(f"{day:<5}{raw_val:>15.4f}{filt_val:>20.4f}{abs_diff:>12.4f}{pct_diff:>9.2f}%")

    print(f"\nMean absolute forecast difference over {HORIZON} days: {sum(diffs) / len(diffs):.4f}")
    print(f"Max absolute forecast difference: {max(diffs):.4f}")

    plt.figure(figsize=(10, 6))
    days = range(1, HORIZON + 1)
    plt.plot(days, raw_forecast, label="Raw ARIMA Forecast", marker='o')
    plt.plot(days, filtered_forecast, label="Filtered ARIMA Forecast", marker='x')
    plt.title(f"{CITY}: {HORIZON}-day forecast, raw vs. Kalman-filtered ARIMA")
    plt.xlabel("Day ahead")
    plt.ylabel("Forecast price")
    plt.gca().ticklabel_format(useOffset=False, style='plain', axis='y')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()