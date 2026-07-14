import pandas as pd
import pytest

from pvpredict.location import Location
from pvpredict.system import PVSystem


@pytest.fixture
def phoenix() -> Location:
    return Location(latitude=33.45, longitude=-112.07, altitude=331, timezone="America/Phoenix")


@pytest.fixture
def small_system() -> PVSystem:
    return PVSystem(capacity_kw=5.0, tilt=20.0, azimuth=180.0)


@pytest.fixture
def synthetic_weather() -> pd.DataFrame:
    times = pd.date_range("2026-06-01", periods=48, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": times,
            "temp_air": 30.0,
            "wind_speed": 2.0,
            "cloud_cover": 20.0,
            "humidity": 40.0,
        }
    )
