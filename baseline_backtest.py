"""
walk-forward backtest of BaselineArimaMonteCArlo across all 5 cities, score
with pooled pinball loss. Produces the first concrete benchmark number the hybrid model
will need to beat to show improvement.
"""

import pandas as pd
from globe_forecast.data.loader import MasterDataLoader
from globe_forecast.baseline.arima_mc import BaselineArimaMonteCarlo
from globe_forecast.evaluation.walk_forward import run_walk_forward
from globe_forecast.evaluation.pinball_loss import pooled_pinball_loss, DEFAULT_QUANTILE_LEVELS

MIN_TRAIN_SIZE = 756 # 3-year rolling window (252 trading days/year x 3)
HORIZON = 21 # 21-trading-day forecast horizon

def main():
    loader = MasterDataLoader("master_market_data.csv")
    all_results = []
    per_city_summary = []

    for city in loader.available_cities():
        print(f"--- Walk-forward backtest: {city} ---")
        price_series = loader.load_city(city)
        model = BaselineArimaMonteCarlo()
        results = run_walk_forward(
            model, price_series,
            window_size=MIN_TRAIN_SIZE,
            horizon=HORIZON,
            quantile_levels=DEFAULT_QUANTILE_LEVELS,
        )
        if not results:
            print(f"  No origins produced for {city} (insufficient data) — skipping.")
            continue

        city_loss = pooled_pinball_loss(results)
        city_loss_normalized = pooled_pinball_loss(results, normalize=True)
        print(f"  Origins tested: {len(results)}")
        print(f"  Pooled pinball loss ({city}): {city_loss:.4f}, normalized: {city_loss_normalized:.6f}\n")


        per_city_summary.append({
            "City": city,
            "Origins": len(results),
            "Pooled_Pinball_Loss": city_loss,
            "Normalized_Pinball_Loss": city_loss_normalized,
        })
        all_results.extend(results)

    overall_loss_raw = pooled_pinball_loss(all_results)
    overall_loss_normalized = pooled_pinball_loss(all_results, normalize=True)
    term_count = sum(len(r.quantiles) for r in all_results)

    print("=== Overall baseline pooled pinball loss (all cities) ===")
    print(f"Raw (Not comparable across price scales):        {overall_loss_raw:.4f}")
    print(f"Normalized (scale-free, comparable):              {overall_loss_normalized:.6f}")
    print(f"(across {len(all_results)} origins x 7 quantile levels = {term_count} evaluations)")

    summary_df = pd.DataFrame(per_city_summary)
    summary_df.to_csv("globe_forecast/baseline_backtest_summary.csv", index=False)
    print("\nSaved per-city summary to globe_forecast/baseline_backtest_summary.csv")


if __name__ == "__main__":
    main()