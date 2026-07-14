from __future__ import annotations

import pandas as pd
import pvlib

from pvpredict.location import Location


def get_solar_position(location: Location, times: pd.DatetimeIndex) -> pd.DataFrame:
    """Sun position (zenith/elevation/azimuth) at `location` for each of `times`.

    Thin wrapper over `pvlib.solarposition.get_solarposition` - see pvlib docs
    for the returned columns.
    """
    return pvlib.solarposition.get_solarposition(
        times,
        latitude=location.latitude,
        longitude=location.longitude,
        altitude=location.altitude,
    )
