"""
Compare ARIMA(1,1,1) fitted on raw prices vs fitted on the Kalman-filtered series,
same training window -- this constitutes direct evidence for whether Kalman denoising
meaningfully changes what ARIMA learns, following up on the cross-city
Kalman sanity check.
"""

from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA

from globe_forecast.data.loader import MasterDataLoader
from globe_forecast.models.base import PriceSeries
from globe_forecast.hybrid.kalman_garch_mc import HybridKalmanGarchMC

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = PROJECT_ROOT / "master_market_data.csv"

CITY = "New_York" # Can be changed to another index
WINDOW_SIZE = 756
ARIMA_ORDER = (1, 1, 1)

def main() -> None:
    loader = MasterDataLoader(str(CSV_PATH))
    full_series = loader.load_city(CITY)
    first_window_prices = full_series.prices.iloc[:WINDOW_SIZE]
    train_prices = PriceSeries(city=CITY, prices=first_window_prices)

    # ARIMA on raw prices
    raw_values = train_prices.prices.reset_index(drop=True)
    raw_fitted = ARIMA(raw_values, order=ARIMA_ORDER).fit()

    # ARIMA on Kalman-filtered prices, via hybrid model's fit().
    hybrid = HybridKalmanGarchMC(arima_order=ARIMA_ORDER)
    hybrid.fit(train_prices)
    filtered_params = hybrid.arima_params

    print(f"City; {CITY}, window size: {WINDOW_SIZE}")
    print(f"{'Parameter':<12}{'Raw ARIMA':>15}{'Filtered ARIMA':>18}{'Abs diff':>12}{'% diff':>10}")
    for name in raw_fitted.params.index:
        raw_val = raw_fitted.params[name]
        filt_val = filtered_params[name]
        abs_diff = filt_val - raw_val
        pct_diff = (abs_diff / raw_val * 100) if raw_val != 0 else float("nan")
        print(f"{name:<12}{raw_val:>15.6f}{filt_val:>18.6f}{abs_diff:>12.6f}{pct_diff:>9.2f}%")


if __name__ == "__main__":
    main()