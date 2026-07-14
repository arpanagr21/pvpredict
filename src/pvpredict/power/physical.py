from __future__ import annotations

import pandas as pd
import pvlib

from pvpredict.location import Location
from pvpredict.physical.solar_position import get_solar_position
from pvpredict.power.base import PowerModel
from pvpredict.system import PVSystem
from pvpredict.weather.schema import DHI, DNI, GHI, TEMP_AIR, TIMESTAMP, WIND_SPEED


def _pvwatts_power(location: Location, system: PVSystem, features: pd.DataFrame) -> pd.Series:
    """Deterministic PVWatts conversion: plane-of-array irradiance -> Faiman cell
    temperature -> DC power -> AC power. `features` must be indexed by a
    DatetimeIndex and provide `ghi`, `dni`, `dhi`, `temp_air`, `wind_speed`.
    """
    required = {GHI, DNI, DHI, TEMP_AIR, WIND_SPEED}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"features are missing columns required for power modeling: {sorted(missing)}")

    times = features.index
    solar_position = get_solar_position(location, times)

    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=system.tilt,
        surface_azimuth=system.azimuth,
        solar_zenith=solar_position["apparent_zenith"].to_numpy(),
        solar_azimuth=solar_position["azimuth"].to_numpy(),
        dni=features[DNI].to_numpy(),
        ghi=features[GHI].to_numpy(),
        dhi=features[DHI].to_numpy(),
    )

    cell_temperature = pvlib.temperature.faiman(
        poa_global=poa["poa_global"],
        temp_air=features[TEMP_AIR].to_numpy(),
        wind_speed=features[WIND_SPEED].to_numpy(),
    )

    pdc0_w = system.capacity_kw * 1000.0
    dc_power = pvlib.pvsystem.pvwatts_dc(
        effective_irradiance=poa["poa_global"],
        temp_cell=cell_temperature,
        pdc0=pdc0_w,
        gamma_pdc=system.gamma_pdc,
    ) * (1 - system.losses)

    ac_power = pvlib.inverter.pvwatts(
        pdc=dc_power,
        pdc0=pdc0_w,
        eta_inv_nom=system.inverter_efficiency,
    )

    return pd.Series((ac_power / 1000.0).clip(min=0), index=times, name="power_kw")


class PhysicalPowerModel(PowerModel):
    """Default power model: deterministic PVWatts conversion, no training involved."""

    def __init__(self, location: Location, system: PVSystem):
        self.location = location
        self.system = system

    def fit(self, features: pd.DataFrame, actual_power_kw: pd.Series) -> "PhysicalPowerModel":
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        return _pvwatts_power(self.location, self.system, features)


def forecast_power(
    location: Location, system: PVSystem, irradiance: pd.DataFrame, weather: pd.DataFrame
) -> pd.DataFrame:
    """Standalone convenience wrapper: AC power (kW) from a GHI/DNI/DHI forecast
    and a `PVSystem`, without needing to build a `Forecaster`/`PowerModel`.

    `weather` must align with `irradiance` by row and provide `temp_air` and
    `wind_speed`.
    """
    times = pd.DatetimeIndex(pd.to_datetime(irradiance[TIMESTAMP], utc=True))
    weather_indexed = weather.set_index(pd.DatetimeIndex(pd.to_datetime(weather[TIMESTAMP], utc=True)))
    combined = weather_indexed.drop(columns=[GHI, DNI, DHI], errors="ignore").join(
        irradiance.set_index(times)[[GHI, DNI, DHI]], how="left"
    )
    power = _pvwatts_power(location, system, combined)
    return pd.DataFrame({TIMESTAMP: times, "power_kw": power.to_numpy()}).reset_index(drop=True)
