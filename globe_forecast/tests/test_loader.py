import pandas as pd
import pytest

from globe_forecast.data.loader import MasterDataLoader


@pytest.fixture
def csv_file(tmp_path):
    df = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "London_Price": [100.0, 101.0, 102.0, 101.5, 103.0],
            "New_York_Price": [4500.0, 4510.0, 4505.0, 4520.0, 4530.0],
        }
    )
    path = tmp_path / "master_market_data.csv"
    df.to_csv(path, index=False)
    return path


class TestMasterDataLoader:
    def test_available_cities(self, csv_file):
        loader = MasterDataLoader(csv_file)
        assert set(loader.available_cities()) == {"London", "New_York"}

    def test_load_city(self, csv_file):
        loader = MasterDataLoader(csv_file)
        ps = loader.load_city("London")
        assert ps.city == "London"
        assert len(ps) == 5

    def test_load_unknown_city_raises_with_available_list(self, csv_file):
        loader = MasterDataLoader(csv_file)
        with pytest.raises(KeyError, match="London"):
            loader.load_city("Nonexistent")

    def test_load_all(self, csv_file):
        loader = MasterDataLoader(csv_file)
        all_series = loader.load_all()
        assert set(all_series.keys()) == {"London", "New_York"}

    def test_missing_file_raises(self, tmp_path):
        loader = MasterDataLoader(tmp_path / "does_not_exist.csv")
        with pytest.raises(FileNotFoundError):
            loader.load_city("London")