import pandas as pd
import pytest

from pvpredict.power import forecast_power
from pvpredict.system import PVSystem


def test_zero_irradiance_gives_zero_power(phoenix, small_system):
    times = pd.date_range("2026-06-01", periods=3, freq="h", tz="UTC")
    irradiance = pd.DataFrame({"timestamp": times, "ghi": 0.0, "dni": 0.0, "dhi": 0.0})
    weather = pd.DataFrame({"timestamp": times, "temp_air": 20.0, "wind_speed": 1.0})

    result = forecast_power(phoenix, small_system, irradiance, weather)
    assert (result["power_kw"] == 0).all()


def test_positive_irradiance_gives_nonnegative_power(phoenix, small_system):
    times = pd.date_range("2026-06-01T19:00:00Z", periods=1, freq="h")  # ~solar noon in Phoenix
    irradiance = pd.DataFrame({"timestamp": times, "ghi": 900.0, "dni": 800.0, "dhi": 150.0})
    weather = pd.DataFrame({"timestamp": times, "temp_air": 35.0, "wind_speed": 2.0})

    result = forecast_power(phoenix, small_system, irradiance, weather)
    assert (result["power_kw"] >= 0).all()
    assert result["power_kw"].iloc[0] <= small_system.capacity_kw


def test_missing_weather_columns_raise(phoenix, small_system):
    times = pd.date_range("2026-06-01", periods=1, freq="h", tz="UTC")
    irradiance = pd.DataFrame({"timestamp": times, "ghi": 100.0, "dni": 100.0, "dhi": 10.0})
    weather = pd.DataFrame({"timestamp": times})

    with pytest.raises(ValueError):
        forecast_power(phoenix, small_system, irradiance, weather)


def test_pvsystem_validates_capacity():
    with pytest.raises(ValueError):
        PVSystem(capacity_kw=0)


def test_pvsystem_validates_tilt():
    with pytest.raises(ValueError):
        PVSystem(capacity_kw=5.0, tilt=200.0)
