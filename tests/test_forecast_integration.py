from datetime import date

import pandas as pd
import pvlib
import pytest

from pvpredict.correction.ml import MLCloudCorrector
from pvpredict.correction.models import get_model
from pvpredict.forecast import Forecaster
from pvpredict.physical.clearsky import get_clear_sky
from pvpredict.physical.features import physics_features
from pvpredict.power.performance_ratio import PerformanceRatioPowerModel
from pvpredict.power.physical import PhysicalPowerModel
from pvpredict.weather.base import DataFrameProvider
from pvpredict.weather.schema import GHI


def test_end_to_end_forecast_defaults_to_pure_clearsky_physics(phoenix, small_system, synthetic_weather):
    provider = DataFrameProvider(synthetic_weather)
    forecaster = Forecaster(phoenix, small_system, weather_provider=provider)  # default corrector: NoCorrection

    result = forecaster.forecast(days=1)

    assert {"timestamp", "ghi", "dni", "dhi", "power_kw"} <= set(result.columns)
    assert len(result) > 0
    assert not result.isna().any().any()
    assert (result["power_kw"] >= 0).all()
    assert (result["power_kw"] <= small_system.capacity_kw).all()

    # With no corrector supplied, GHI should exactly match the deterministic
    # clear-sky baseline (clear_sky_index == 1), unaffected by the synthetic
    # weather's cloud_cover column.
    times = pd.DatetimeIndex(result["timestamp"])
    expected_ghi = get_clear_sky(phoenix, times)[GHI].to_numpy()
    assert result["ghi"].to_numpy() == pytest.approx(expected_ghi)


def test_fit_then_forecast_with_separate_historical_source(phoenix, small_system, synthetic_weather):
    # Simulate a WMS export used only for training, distinct from the forward-looking
    # forecast source used by `forecast()`.
    wms_weather = synthetic_weather.copy()
    wms_weather["ghi"] = 500.0
    historical_provider = DataFrameProvider(wms_weather)

    future_weather = synthetic_weather.copy()
    future_weather["timestamp"] = future_weather["timestamp"] + pd.Timedelta(days=30)
    forecast_provider = DataFrameProvider(future_weather)

    forecaster = Forecaster(
        phoenix,
        small_system,
        weather_provider=forecast_provider,
        historical_provider=historical_provider,
        corrector=MLCloudCorrector(feature_columns=["cloud_cover"]),
    )
    # weather pulled from historical_provider (the WMS export); the date range is
    # unused by DataFrameProvider but required by the fit() signature in general.
    forecaster.fit(start=date(2026, 6, 1), end=date(2026, 6, 3))
    result = forecaster.forecast(days=1)

    assert len(result) > 0
    assert not result.isna().any().any()


def test_fit_trains_performance_ratio_power_model_from_metered_power(phoenix, small_system, synthetic_weather):
    provider = DataFrameProvider(synthetic_weather)
    physical = PhysicalPowerModel(phoenix, small_system)
    power_model = PerformanceRatioPowerModel(
        physical_model=physical,
        model=get_model("random_forest", n_estimators=5, random_state=0),
        feature_columns=["cloud_cover"],
    )
    forecaster = Forecaster(phoenix, small_system, weather_provider=provider, power_model=power_model)

    # Training weather has only `ghi` (the common case: a basic WMS pyranometer
    # measures GHI, not DNI/DHI) - fit() should derive dni/dhi via Erbs internally.
    times = pd.DatetimeIndex(pd.to_datetime(synthetic_weather["timestamp"], utc=True))
    physics = physics_features(phoenix, times)
    weather_with_ghi = synthetic_weather.copy()
    weather_with_ghi["ghi"] = physics["clear_sky_ghi"].to_numpy()

    decomposed = pvlib.irradiance.erbs(
        ghi=weather_with_ghi["ghi"].to_numpy(), zenith=physics["solar_zenith"].to_numpy(), datetime_or_doy=times
    )
    combined = weather_with_ghi.set_index(times).join(physics, how="left")
    combined = combined.assign(
        dni=decomposed["dni"].to_numpy().clip(min=0), dhi=decomposed["dhi"].to_numpy().clip(min=0)
    )
    # Synthetic metered power: 80% of what pure physics would predict for this same weather.
    physics_power = physical.predict(combined)
    actual_power = physics_power * 0.8

    forecaster.fit(
        start=date(2026, 6, 1), end=date(2026, 6, 3), actual_power_kw=actual_power, weather=weather_with_ghi
    )
    result = forecaster.forecast(days=1)

    assert len(result) > 0
    assert not result.isna().any().any()
    assert (result["power_kw"] >= 0).all()


def test_fit_raises_when_no_training_target_available(phoenix, small_system):
    weather_no_ghi = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-06-01", periods=24, freq="h", tz="UTC"),
            "temp_air": 25.0,
            "wind_speed": 2.0,
        }
    )
    forecaster = Forecaster(phoenix, small_system, weather_provider=DataFrameProvider(weather_no_ghi))
    with pytest.raises(ValueError):
        forecaster.fit(start=date(2026, 6, 1), end=date(2026, 6, 2))
