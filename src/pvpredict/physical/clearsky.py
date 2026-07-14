from __future__ import annotations

import pandas as pd
import pvlib

from pvpredict.location import Location
from pvpredict.weather.schema import DHI, DNI, GHI


def get_clear_sky(location: Location, times: pd.DatetimeIndex, model: str = "ineichen") -> pd.DataFrame:
    """Clear-sky GHI/DNI/DHI ceiling for `location` at `times`.

    Thin wrapper over `pvlib.location.Location.get_clearsky`, which handles
    Linke turbidity lookup automatically for the Ineichen model. This is the
    deterministic physical baseline that correctors scale down to account for
    clouds and other real-world attenuation.
    """
    pvlib_location = pvlib.location.Location(
        latitude=location.latitude,
        longitude=location.longitude,
        altitude=location.altitude,
        tz="UTC",
    )
    clearsky = pvlib_location.get_clearsky(times, model=model)
    return clearsky.rename(columns={"ghi": GHI, "dni": DNI, "dhi": DHI})
