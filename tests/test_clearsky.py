import pandas as pd

from pvpredict.physical.clearsky import get_clear_sky
from pvpredict.weather.schema import DHI, DNI, GHI


def test_clearsky_is_zero_at_night(phoenix):
    midnight = pd.DatetimeIndex(["2026-06-01T07:00:00Z"])  # ~midnight local (UTC-7)
    clearsky = get_clear_sky(phoenix, midnight)
    assert clearsky[GHI].iloc[0] == 0


def test_clearsky_is_positive_at_solar_noon(phoenix):
    noon = pd.DatetimeIndex(["2026-06-01T19:00:00Z"])  # ~noon local (UTC-7)
    clearsky = get_clear_sky(phoenix, noon)
    assert clearsky[GHI].iloc[0] > 0
    assert clearsky[DNI].iloc[0] > 0
    assert clearsky[DHI].iloc[0] >= 0


def test_clearsky_columns_non_negative(phoenix):
    times = pd.date_range("2026-06-01", periods=48, freq="h", tz="UTC")
    clearsky = get_clear_sky(phoenix, times)
    assert (clearsky[[GHI, DNI, DHI]] >= 0).all().all()
