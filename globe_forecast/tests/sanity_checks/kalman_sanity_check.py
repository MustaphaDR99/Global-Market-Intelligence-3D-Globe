"""
Checks:
- Q (process noise) and R (measurement noise) aren't degenrate (~0)
- Visually, filtered line should look like a smoothed version of the raw line.
  Tracking it closely but with the day-today jitter damped out. Otherwise, Q collapsed to ~0.
  If it is indistinguishable from the raw series, R collapsed to ~0.
"""

from pathlib import Path
import matplotlib.pyplot as plt

from globe_forecast.data.loader import MasterDataLoader
from globe_forecast.models.base import PriceSeries
from globe_forecast.hybrid.kalman_filter import KalmanLocalLevelFilter

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = PROJECT_ROOT / "master_market_data.csv"

CITY = "New_York" # Can be changed to another city
WINDOW_SIZE = 756 # same rolling window size as baseline_backtest.py

def main() -> None:
    loader = MasterDataLoader(str(CSV_PATH))
    full_series = loader.load_city(CITY)

    # We use just the first WINDOW_SIZE observations with a plain slice.
    first_window_prices = full_series.prices.iloc[:WINDOW_SIZE]
    train_prices = PriceSeries(city=CITY, prices=first_window_prices)

    kalman = KalmanLocalLevelFilter()
    filtered_prices = kalman.fit_transform(train_prices)

    print(f"City: {CITY}")
    print(f"Estimated Q (process noise variance):     {kalman.estimated_q:.6f}")
    print(f"Estimated R (measurement noise variance):     {kalman.estimated_r:.6f}")
    print(f"Q/R ratio:                                      {kalman.estimated_q / kalman.estimated_r:.6f}")

    if kalman.estimated_q < 1e-6:
        print("WARNING: Q near zero. Filter may be ignoring the random-walk drift entirely.")
    if kalman.estimated_r < 1e-6:
        print("WARNING: R near zero. Filter is barely denoising (filtered ~= raw).")

    residual = train_prices.prices - filtered_prices.prices
    print(residual.describe())
    print(f"Mean absolute deviation (raw - filtered): {residual.abs().mean():.4f}")
    print(f"Max absolute deviation:                    {residual.abs().max():.4f}")

    # To distinguish both lines: first 60 days
    zoom_days = 60
    plt.figure(figsize=(12, 6))
    plt.plot(train_prices.dates[:zoom_days], train_prices.prices.iloc[:zoom_days],
             label="Raw price", marker='o', alpha=0.6)
    plt.plot(filtered_prices.dates[:zoom_days], filtered_prices.prices.iloc[:zoom_days],
         label="Kalman-filtered (local level)", marker='x', linewidth=2)
    plt.title(f"{CITY}: raw vs. filtered, first ({zoom_days}-days)")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()