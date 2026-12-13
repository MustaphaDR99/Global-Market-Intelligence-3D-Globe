"""
Frequency-polygon histogram of Kalman filtering residuals (raw - filtered
price), overlaid for all 5 cities. Normalized per city by that city's own
sqrt(Q) (typical day-to-day move) -- since raw residual scale differs by ~30x across
cities purely due to price level, which would make narrower distributions
invisible on a shared x-axis otherwise. Maps to kalman_sanity_check.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from globe_forecast.data.loader import MasterDataLoader
from globe_forecast.models.base import PriceSeries
from globe_forecast.hybrid.kalman_filter import KalmanLocalLevelFilter

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = PROJECT_ROOT / "master_market_data.csv"

CITIES = ["New_York", "London", "Frankfurt", "Tokyo", "Paris"]
WINDOW_SIZE = 756
N_BINS = 30


def frequency_polygon(ax, data, label, bins=N_BINS):
    """Plot a frequency polygon"""
    counts, edges = np.histogram(data, bins=bins)
    midpoints = (edges[:-1] + edges[1:]) / 2
    ax.plot(midpoints, counts, marker='o', markersize=3, label=label)


def main() -> None:
    loader = MasterDataLoader(str(CSV_PATH))
    fig, ax = plt.subplots(figsize=(12, 7))

    for city in CITIES:
        full_series = loader.load_city(city)
        first_window_prices = full_series.prices.iloc[:WINDOW_SIZE]
        train_prices = PriceSeries(city=city, prices=first_window_prices)

        kalman = KalmanLocalLevelFilter()
        filtered_prices = kalman.fit_transform(train_prices)

        residual = train_prices.prices - filtered_prices.prices
        normalized_residual = residual / (kalman.estimated_q ** 0.5)

        frequency_polygon(ax, normalized_residual, label=city)

    ax.set_title("Kalman filtering residuals (raw \u2212 filtered), normalized by each city's \u221aQ")
    ax.set_xlabel("Residual, as a fraction of a typical day's move")
    ax.set_ylabel("Count (out of 756 observations)")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()