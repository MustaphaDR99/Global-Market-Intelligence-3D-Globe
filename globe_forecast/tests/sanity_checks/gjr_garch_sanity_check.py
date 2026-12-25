"""
Checks:
fit the Kalman -> ARIMA -> GJR-GARCH chain on one city's first 756-day training
window, print the fitted parameters with sanity-bound checks, and plot the fitted volatility band
vs. ARIMA residuals.
Should widen/narrow with real volatility clustering rather than a staying flat.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from globe_forecast.data.loader import MasterDataLoader
from globe_forecast.models.base import PriceSeries
from globe_forecast.hybrid.kalman_garch_mc import HybridKalmanGarchMC

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = PROJECT_ROOT / "master_market_data.csv"

CITY = "New_York" # Can be changed to another city
WINDOW_SIZE = 756

def main() -> None:
    loader = MasterDataLoader(str(CSV_PATH))
    full_series = loader.load_city(CITY)

    # We use just the first WINDOW_SIZE observations with a plain slice.
    first_window_prices = full_series.prices.iloc[:WINDOW_SIZE]
    train_prices = PriceSeries(city=CITY, prices=first_window_prices)

    model = HybridKalmanGarchMC()
    model.fit(train_prices)

    print(f"City: {CITY}")
    print("\n--- GJR-GARCH(1,1)-t fitted parameters ---")
    params = model.garch_params
    for name, value in params.items():
        print(f"{name:12s}: {value:10.6f}")

    print("\n --- Sanity checks ---")
    checks = {
        "omega >= 0":                        params["omega"] > 0,
        "alpha >= 0":                       params["alpha"] >= 0,
        "beta >= 0":                        params["beta"] >= 0,
        "gamma >= 0 (leverage sign)":       params["gamma"] >= 0,
        "nu > 2 (finite variance)":         params["nu"] > 2,
        "persistence < 1 (stationary)":     params["persistence"] < 1,
    }
    for description, passed in checks.items():
        print(f"{description:32s}: {'PASS' if passed else '** FAIL -- investigate **'}")

    print("\n--- omega boundary diagnostic ---")
    print(f"omega std error: {model._garch_model._fitted_model.std_err['omega']}")
    print(f"omega p-value:   {model._garch_model._fitted_model.pvalues['omega']}")

    vol_forecast = model.forecast_garch_volatility(horizon=21)
    print("\nNext-21 day volatility forecast:")
    print(f" day 1-3: {np.round(vol_forecast[:3], 4)}")
    print(f" day 19-21: {np.round(vol_forecast[-3:], 4)}")

    residuals = model.arima_residuals
    in_sample_vol = model.garch_in_sample_volatility

    print("\n--- ARIMA diffuse-initialization diagnostics ---")
    print(f"loglikelihood_burn: {model._fitted_arima.loglikelihood_burn}")
    print(f"nobs_diffuse:       {model._fitted_arima.nobs_diffuse}")
    print(f"first 20 residuals: {np.round(model.arima_residuals.head(20).values, 2)}")

    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(residuals.values, color="steelblue", linewidth=0.8, label="ARIMA residual")
    ax.fill_between(
        range(len(residuals)),
        (-2) * in_sample_vol.values,
        2 * in_sample_vol.values,
        color="orange", alpha=0.25, label="±2 x fitted conditional volatility",
    )
    ax.set_title(f"{CITY}: GJR-GARCH volatility band vs ARIMA residuals")
    ax.set_xlabel("Trading day index (within training window)")
    ax.set_ylabel("Price residual")
    ax.legend(loc="best")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()