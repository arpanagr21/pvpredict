from __future__ import annotations

import pandas as pd
import pvlib

from pvpredict.location import Location
from pvpredict.physical.clearsky import get_clear_sky
from pvpredict.physical.solar_position import get_solar_position
from pvpredict.weather.schema import GHI

SOLAR_ZENITH = "solar_zenith"
CLEAR_SKY_GHI = "clear_sky_ghi"
DAY_OF_YEAR = "day_of_year"
AIRMASS = "airmass"

_NIGHT_AIRMASS = 40.0  # sentinel for below-horizon airmass, which is undefined/NaN otherwise


def physics_features(location: Location, times: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic, physics-derived feature columns for `times` at `location`.

    Every column is computed from location + time alone (solar geometry and
    the clear-sky physical baseline) - no measured or forecast data
    involved, so these are exactly reproducible and never missing. Meant to
    sit alongside WMS-measured and Open-Meteo fields as `MLCloudCorrector`
    inputs: `solar_zenith`, `clear_sky_ghi`, `day_of_year`, `airmass`.
    """
    solar_position = get_solar_position(location, times)
    clear_sky = get_clear_sky(location, times)
    zenith = solar_position["apparent_zenith"]
    airmass = pvlib.atmosphere.get_relative_airmass(zenith).clip(upper=_NIGHT_AIRMASS).fillna(_NIGHT_AIRMASS)

    return pd.DataFrame(
        {
            SOLAR_ZENITH: zenith.to_numpy(),
            CLEAR_SKY_GHI: clear_sky[GHI].to_numpy(),
            DAY_OF_YEAR: times.dayofyear,
            AIRMASS: airmass.to_numpy(),
        },
        index=times,
    )
