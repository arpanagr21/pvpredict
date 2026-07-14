from __future__ import annotations

import pandas as pd
import pvlib

from pvpredict.correction.base import Corrector
from pvpredict.location import Location
from pvpredict.physical.features import CLEAR_SKY_GHI, SOLAR_ZENITH, physics_features
from pvpredict.weather.schema import DHI, DNI, GHI, TIMESTAMP


def forecast_irradiance(location: Location, weather: pd.DataFrame, corrector: Corrector) -> pd.DataFrame:
    """Hybrid GHI/DNI/DHI forecast: physical clear-sky baseline scaled by `corrector`.

    `weather` must have a `timestamp` column plus whatever columns
    `corrector.predict` needs. Deterministic physics features (solar
    zenith, clear-sky GHI, day-of-year, airmass - see `physical.features`)
    are computed and merged in automatically, so any corrector can use them
    alongside the raw weather columns without the caller wiring that up.

    The clear-sky index predicted by `corrector` scales clear-sky GHI down to
    a real-world estimate; DNI/DHI are then re-derived from that corrected
    GHI via the Erbs decomposition model (rather than naively scaling DNI/DHI
    by the same factor), which keeps the direct/diffuse split physically
    consistent with the corrected GHI.
    """
    times = pd.DatetimeIndex(pd.to_datetime(weather[TIMESTAMP], utc=True))
    features = physics_features(location, times)

    weather_indexed = weather.set_index(times).join(features, how="left")
    clear_sky_index = corrector.predict(weather_indexed).clip(lower=0, upper=1.2)

    corrected_ghi = (features[CLEAR_SKY_GHI].to_numpy() * clear_sky_index.to_numpy()).clip(min=0)

    decomposed = pvlib.irradiance.erbs(
        ghi=corrected_ghi,
        zenith=features[SOLAR_ZENITH].to_numpy(),
        datetime_or_doy=times,
    )

    return pd.DataFrame(
        {
            TIMESTAMP: times,
            GHI: corrected_ghi,
            DNI: decomposed["dni"].to_numpy().clip(min=0),
            DHI: decomposed["dhi"].to_numpy().clip(min=0),
        }
    ).reset_index(drop=True)
