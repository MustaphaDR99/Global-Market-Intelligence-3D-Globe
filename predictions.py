"""
Thin wrapper around globe_forecast.baseline.arima_mc.BaselineArimaMonteCarlo.
From previous version, the ARIMA+Monte Carlo logic itself now lives BaselineArimaMonteCarlo
(leak-safe GBM stats, unit-test, shared ForecastModel interface with the hybrid model). This file now
only produce market_predictions.xlsx in the exact shape 3_dimensional_globe.py expects.
"""



import os
import pandas as pd

from globe_forecast.baseline.arima_mc import BaselineArimaMonteCarlo
from globe_forecast.models.base import PriceSeries


def load_target_market():
    """Loads Phase 2 data and automatically selects the #1 ranked city."""
    df_insight = pd.read_csv("market_insight.csv", index_col=0)
    best_city = df_insight.index[0]
    stats = df_insight.loc[best_city]
    return best_city, stats


def run_arima(city, df_prices, days=30):
    """Fits BaselineArimaMonteCarlo and returns (forecast_df, fitted_model).
       The model is returned too so run_monte_carlo() reuses the same dit rather than fitting again."""
    print(f"--- Running ARIMA Model for {city} ({days} days) ---")

    # Isolate the historical prices for our target city
    prices = df_prices[f"{city}_Price"].dropna()
    price_series = PriceSeries(city, prices)

    # Fit the basic ARIMA(1, 1, 1) model
    # (1 autoregressive term, 1 difference to make it stationary, 1 moving average term)
    model = BaselineArimaMonteCarlo()
    model.fit(price_series)
    # Forecast the next 'n' days
    forecast = model.arima_forecast_path(horizon=days)

    # Create future business dates for the index
    last_date = prices.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days, freq='B')
    df_forecast = pd.DataFrame({"ARIMA_Forecast_Price": forecast.values}, index=future_dates)

    # Check the trend direction
    start_price = prices.iloc[-1]
    end_price = forecast.iloc[-1]
    trend = "UP" if end_price > start_price else "DOWN"
    print(f"ARIMA Trend Conclusion: {trend} (From {start_price:.2f} to {end_price:.2f})\n")

    return df_forecast, model


def run_monte_carlo(model, days=30):
    """Runs 10,000 Geometric Brownian Motion simulations.
       Here signature changed from (city, stats, days, sims) to (model, days) because GBM
       stats now come from the same fitted model as the ARIMA stage"""
    print(f"--- Running Monte Carlo for ({days} days) ---")
    summary = model.monte_carlo_summary(horizon=days)

    print(f"Monte Carlo Probability of Profit: {summary['Probability of Profit']:.2%}")
    print(f"Expected Mean Price: {summary['Expected Mean Price']:.2f}")
    print(f"Worst-Case Scenario (5%): {summary['Worst Case (5th Pct)']:.2f}")
    print(f"Best-Case Scenario (95%): {summary['Best Case (95th Pct)']:.2f}\n")

    # The Monte Carlo summary is returned as a data frame with metric and value
    df_mc_summary = pd.DataFrame({
        "Metric": list(summary.keys()),
        "Value": list(summary.values()),
    })
    return df_mc_summary


if __name__ == "__main__":
    try:
        target_city, target_stats = load_target_market()
        print(f"Prediction on target Market: {target_city} (Ranked #1)\n")
        df_master = pd.read_csv("master_market_data.csv", index_col=0, parse_dates=True)

        df_arima, fitted_model = run_arima(target_city, df_master)
        df_mc = run_monte_carlo(fitted_model)


        filename = "market_predictions.xlsx"
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            df_arima.to_excel(writer, sheet_name="ARIMA_Forecast")
            df_mc.to_excel(writer, sheet_name="Monte_Carlo_Summary", index=False)

        if os.path.exists(filename):
            print(
                f"SUCCESS: Predictive data saved to {filename} to sheets: ARIMA_Forecast, Monte_Carlo_Summary)")

    except Exception as e:
        print(f"CRITICAL ERROR in Prediction Pipeline: {e}")