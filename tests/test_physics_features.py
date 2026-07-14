import pandas as pd

from pvpredict.physical.features import AIRMASS, CLEAR_SKY_GHI, DAY_OF_YEAR, SOLAR_ZENITH, physics_features


def test_columns_present_and_finite(phoenix):
    times = pd.date_range("2026-06-01", periods=48, freq="h", tz="UTC")
    features = physics_features(phoenix, times)

    assert {SOLAR_ZENITH, CLEAR_SKY_GHI, DAY_OF_YEAR, AIRMASS} <= set(features.columns)
    assert not features.isna().any().any()
    assert (features[CLEAR_SKY_GHI] >= 0).all()
    assert (features[AIRMASS] > 0).all()


def test_day_of_year_matches_timestamp(phoenix):
    times = pd.date_range("2026-06-01", periods=2, freq="h", tz="UTC")
    features = physics_features(phoenix, times)
    assert features[DAY_OF_YEAR].iloc[0] == times[0].dayofyear


def test_reproducible_given_same_inputs(phoenix):
    times = pd.date_range("2026-06-01", periods=24, freq="h", tz="UTC")
    first = physics_features(phoenix, times)
    second = physics_features(phoenix, times)
    pd.testing.assert_frame_equal(first, second)
