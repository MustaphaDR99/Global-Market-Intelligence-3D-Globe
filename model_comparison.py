"""
Runs the three models on exactly the same forecast dates and saves one loss
per model, city and date.
The Diebold-Mariano test will read the output file.
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import EstimationWarning

from baseline_backtest import HORIZON, MIN_TRAIN_SIZE
from globe_forecast.baseline.arima_mc import BaselineArimaMonteCarlo
from globe_forecast.data.loader import MasterDataLoader
from globe_forecast.evaluation.pinball_loss import DEFAULT_QUANTILE_LEVELS, pooled_pinball_loss
from globe_forecast.evaluation.walk_forward import run_walk_forward
from globe_forecast.hybrid.control_model import ControlKalmanArimaMC
from globe_forecast.hybrid.kalman_garch_mc import HybridKalmanGarchMC

warnings.filterwarnings("ignore", message="Non-stationary starting", category=EstimationWarning)
warnings.filterwarnings("ignore", message="Non-invertible starting", category=EstimationWarning)

SEED = 42
OUTPUT_PATH = "globe_forecast/model_comparison_losses.csv"

def build_models() -> dict:
    np.random.seed(SEED)
    return {
        "Baseline": BaselineArimaMonteCarlo(),
        "Control": ControlKalmanArimaMC(seed=SEED),
        "Hybrid": HybridKalmanGarchMC(seed=SEED),
    }

def main() -> None:
    loader = MasterDataLoader("master_market_data.csv")
    rows = []

    for city in loader.available_cities():
        print(f"Running {city}...")
        prices = loader.load_city(city)
        for name, model in build_models().items():
            results = run_walk_forward(
                model, prices, MIN_TRAIN_SIZE, HORIZON, DEFAULT_QUANTILE_LEVELS
            )
            for r in results:
                rows.append({
                    "City": city,
                    "Origin": r.origin_date,
                    "Model": name,
                    # Loss of this single forecast, averaged over its 7 quantiles
                    "Loss": pooled_pinball_loss([r], normalize=True),
                    "In_band": r.quantiles[0.05] <= r.realised_price <= r.quantiles[0.95],
                })

    losses = pd.DataFrame(rows)
    losses.to_csv(OUTPUT_PATH, index=False)

    order = ["Baseline", "Control", "Hybrid"]
    table = losses.pivot_table(index="City", columns="Model", values="Loss", sort=False)[order]
    table.loc["ALL"] = losses.groupby("Model")["Loss"].mean()
    print("\nNormalized pinball loss (lower is better)")
    print(table.round(6).to_string())
    print("\nPrices inside the 5-95% band (ideal: 0.90)")
    print(losses.groupby("Model")["In_band"].mean().round(3).to_string())

if __name__ == "__main__":
    main()