"""
Loads master_market_data.csv into validated PriceSeries per city.

Note: The CSV's column layout is assumed wide-format, one price column per city.
If pipeline.py's output schema changes, the load_all() method will raise a KeyError pointing
available_cities() rather than misreading columns.
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd
from globe_forecast.models.base import PriceSeries

DEFAULT_CSV_PATH = Path("master_market_data.csv")

class MasterDataLoader:
    """
    The CSV is read once, on first access and the cached.
    """

    def __init__(self, csv_path: Path | str = DEFAULT_CSV_PATH) -> None:
        self._csv_path = Path(csv_path)
        self._raw: pd.DataFrame | None = None

    def _ensure_loaded(self) -> pd.DataFrame:
        if self._raw is None:
            if not self._csv_path.exists():
                raise FileNotFoundError(f"No such file: {self._csv_path}")
            df = pd.read_csv(self._csv_path, parse_dates=["Date"])
            df = df.set_index("Date").sort_index()
            self._raw = df
        return self._raw

    def available_cities(self) -> list[str]:
        df = self._ensure_loaded()
        return [col[: -len("_Price")] for col in df.columns if col.endswith("_Price")]

    def load_city(self, city: str) -> PriceSeries:
        df = self._ensure_loaded()
        column = f"{city}_Price"
        if column not in df.columns:
            raise KeyError(f"{city!r} not found. Available cities: {self.available_cities()}")
        series = df[column].dropna()
        return PriceSeries(city=city, prices=series)

    def load_all(self) -> dict[str, PriceSeries]:
        return {city: self.load_city(city) for city in self.available_cities()}