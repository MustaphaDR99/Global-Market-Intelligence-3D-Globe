"""
Walk-forward backtest of HybridKalmanGarchMC on all 5 cities, with exactly
the same window, horizon and quantile levels as baseline_backtest.py
"""

import warnings
import pandas as pd

from statsmodels.tools.sm_exceptions import EstimationWarning
from baseline_backtest import HORIZON, MIN_TRAIN_SIZE
from globe_forecast.data.loader import MasterDataLoader
from globe_forecast.evaluation.pinball_loss import DEFAULT_QUANTILE_LEVELS, pooled_pinball_loss
from globe_forecast.evaluation.walk_forward import run_walk_forward
from globe_forecast.hybrid.kalman_garch_mc import HybridKalmanGarchMC

warnings.filterwarnings("ignore", message="Non-stationary starting", category=EstimationWarning)
warnings.filterwarnings("ignore", message="Non-invertible starting", category=EstimationWarning)
SEED = 42

def main() -> None:
    loader = MasterDataLoader("master_market_data.csv")
    baseline = pd.read_csv("globe_forecast/baseline_backtest_summary.csv", index_col="City")
    all_results, summary = [], []

    for city in loader.available_cities():
        results = run_walk_forward(
            HybridKalmanGarchMC(seed=SEED),
            loader.load_city(city),
            window_size=MIN_TRAIN_SIZE,
            horizon=HORIZON,
            quantile_levels=DEFAULT_QUANTILE_LEVELS,
        )
        # Share of real prices that landed between the 5% and 95% quantiles
        coverage = sum(
            r.quantiles[0.05] <= r.realised_price <= r.quantiles[0.95] for r in results
        ) / len(results)
        loss = pooled_pinball_loss(results, normalize=True)
        change = 100 * (loss / baseline.loc[city, "Normalized_Pinball_Loss"] - 1)
        print(f"{city:10s} loss {loss:.6f} vs baseline {change:+.2f}% coverage {coverage:.1%}")

        summary.append({
            "City": city,
            "Origins": len(results),
            "Pooled_Pinball_Loss": pooled_pinball_loss(results),
            "Normalized_Pinball_Loss": loss,
            "Coverage_90": coverage,
        })
        all_results.extend(results)


    print(f"ALL CITIES normalized loss: {pooled_pinball_loss(all_results, normalize=True):.6f}")
    pd.DataFrame(summary).to_csv("globe_forecast/hybrid_backtest_summary.csv", index=False)

if __name__ == "__main__":
    main()