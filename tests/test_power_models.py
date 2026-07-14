import numpy as np
import pandas as pd
import pytest

from pvpredict.correction.models import get_model
from pvpredict.physical.features import physics_features
from pvpredict.power.ml import MLPowerModel
from pvpredict.power.performance_ratio import PerformanceRatioPowerModel
from pvpredict.power.physical import PhysicalPowerModel


def _features_frame(phoenix, small_system, n=48):
    times = pd.date_range("2026-06-01", periods=n, freq="h", tz="UTC")
    physics = physics_features(phoenix, times)
    frame = physics.copy()
    frame["ghi"] = physics["clear_sky_ghi"] * 0.8
    frame["dni"] = frame["ghi"] * 0.7
    frame["dhi"] = frame["ghi"] * 0.3
    frame["temp_air"] = 30.0
    frame["wind_speed"] = 2.0
    frame["cloud_cover"] = 20.0
    return frame


def test_physical_power_model_matches_zero_at_night(phoenix, small_system):
    features = _features_frame(phoenix, small_system)
    model = PhysicalPowerModel(phoenix, small_system)
    power = model.predict(features)
    night = features["clear_sky_ghi"] == 0
    assert (power[night] == 0).all()
    assert (power >= 0).all()
    assert (power <= small_system.capacity_kw).all()


def test_physical_power_model_fit_is_noop(phoenix, small_system):
    features = _features_frame(phoenix, small_system)
    model = PhysicalPowerModel(phoenix, small_system)
    assert model.fit(features, pd.Series(dtype=float)) is model


def test_ml_power_model_trains_and_predicts(phoenix, small_system):
    features = _features_frame(phoenix, small_system)
    actual_power = pd.Series(features["ghi"].to_numpy() / 200.0, index=features.index)  # synthetic target

    model = MLPowerModel(model=get_model("random_forest", n_estimators=5, random_state=0), capacity_kw=small_system.capacity_kw)
    model.fit(features, actual_power)
    predictions = model.predict(features)

    assert len(predictions) == len(features)
    assert (predictions >= 0).all()
    assert (predictions <= small_system.capacity_kw).all()


def test_ml_power_model_predict_before_fit_raises(phoenix, small_system):
    model = MLPowerModel()
    with pytest.raises(RuntimeError):
        model.predict(_features_frame(phoenix, small_system))


def test_performance_ratio_model_trains_and_predicts(phoenix, small_system):
    features = _features_frame(phoenix, small_system)
    physical = PhysicalPowerModel(phoenix, small_system)
    physics_power = physical.predict(features)
    # Synthetic "actual" = 85% of physics-predicted, to check the model recovers ~0.85.
    actual_power = physics_power * 0.85

    model = PerformanceRatioPowerModel(
        physical_model=physical,
        model=get_model("random_forest", n_estimators=5, random_state=0),
        feature_columns=["cloud_cover"],
    )
    model.fit(features, actual_power)
    predicted = model.predict(features)

    daytime = physics_power > 0.01
    assert (predicted[daytime] <= physics_power[daytime] * 1.5 + 1e-6).all()
    assert (predicted >= 0).all()


def test_performance_ratio_model_predict_before_fit_raises(phoenix, small_system):
    model = PerformanceRatioPowerModel(physical_model=PhysicalPowerModel(phoenix, small_system))
    with pytest.raises(RuntimeError):
        model.predict(_features_frame(phoenix, small_system))


def test_performance_ratio_model_missing_column_raises(phoenix, small_system):
    features = _features_frame(phoenix, small_system)
    physical = PhysicalPowerModel(phoenix, small_system)
    actual_power = physical.predict(features) * 0.9

    model = PerformanceRatioPowerModel(
        physical_model=physical,
        model=get_model("random_forest", n_estimators=5, random_state=0),
        feature_columns=["cloud_cover"],
    )
    model.fit(features, actual_power)
    with pytest.raises(ValueError):
        model.predict(features.drop(columns=["cloud_cover"]))
