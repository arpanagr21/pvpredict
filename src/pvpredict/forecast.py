from __future__ import annotations

from datetime import date

import pandas as pd
import pvlib

from pvpredict.correction.base import Corrector
from pvpredict.correction.no_correction import NoCorrection
from pvpredict.irradiance import forecast_irradiance
from pvpredict.location import Location
from pvpredict.physical.features import CLEAR_SKY_GHI, SOLAR_ZENITH, physics_features
from pvpredict.power.base import PowerModel
from pvpredict.power.physical import PhysicalPowerModel
from pvpredict.system import PVSystem
from pvpredict.weather.base import WeatherProvider
from pvpredict.weather.open_meteo import OpenMeteoProvider
from pvpredict.weather.schema import DHI, DNI, GHI, TIMESTAMP


class Forecaster:
    """Top-level facade: Location + PVSystem -> irradiance and power forecast.

    Defaults to `OpenMeteoProvider` for weather, `NoCorrection` (pure
    deterministic clear-sky physics, no cloud adjustment) for irradiance, and
    `PhysicalPowerModel` (deterministic PVWatts) for power - so the zero-setup
    path never relies on an unproven empirical model. Pass your own
    `weather_provider` (e.g. `DataFrameProvider` wrapping your own raw data),
    `corrector` (e.g. a trained `MLCloudCorrector`), or `power_model` (e.g. a
    trained `PerformanceRatioPowerModel` or `MLPowerModel`) to customize each
    stage independently.

    `weather_provider` and `historical_provider` are deliberately separate:
    `forecast()` always needs a source that can predict the future (e.g.
    Open-Meteo), while training data for `fit()` often comes from a
    different place entirely - an on-site weather monitoring station (WMS),
    a data warehouse export, etc. - which can never provide a forward-looking
    forecast. If `historical_provider` is omitted it defaults to
    `weather_provider`; pass it explicitly (e.g. `DataFrameProvider(wms_df)`)
    when training and forecasting data come from different sources.
    """

    def __init__(
        self,
        location: Location,
        system: PVSystem,
        weather_provider: WeatherProvider | None = None,
        historical_provider: WeatherProvider | None = None,
        corrector: Corrector | None = None,
        power_model: PowerModel | None = None,
    ):
        self.location = location
        self.system = system
        self.weather_provider = weather_provider or OpenMeteoProvider()
        self.historical_provider = historical_provider or self.weather_provider
        self.corrector = corrector or NoCorrection()
        self.power_model = power_model or PhysicalPowerModel(location, system)

    def forecast(self, days: int = 14) -> pd.DataFrame:
        """Forecast GHI/DNI/DHI and AC power for the next `days` days."""
        weather = self.weather_provider.get_forecast(self.location, days)
        irradiance = forecast_irradiance(self.location, weather, self.corrector)

        features = self._build_features(weather, irradiance)
        power = self.power_model.predict(features)

        result = irradiance.copy()
        result["power_kw"] = power.to_numpy()
        return result

    def fit(
        self,
        start: date,
        end: date,
        actual_ghi: pd.Series | None = None,
        actual_power_kw: pd.Series | None = None,
        weather: pd.DataFrame | None = None,
    ) -> "Forecaster":
        """Fit `self.corrector` and/or `self.power_model` on historical data over [start, end].

        `weather` may include extra columns for either model to learn from
        (e.g. a WMS export); if omitted, it's pulled from
        `historical_provider.get_historical`. Stick to columns that are
        either deterministic (see `physical.features.physics_features`,
        merged in automatically), WMS-measured, or Open-Meteo fields.

        `actual_ghi` (ground-truth irradiance) trains `self.corrector` if
        given (or falls back to the weather source's own `ghi` column).
        `actual_power_kw` (metered AC power) trains `self.power_model` if
        given - only meaningful if `power_model` is a trainable one (e.g.
        `PerformanceRatioPowerModel`, `MLPowerModel`); `PhysicalPowerModel`
        ignores it. At least one of the two must end up with training data,
        or there's nothing for this call to do.
        """
        if weather is None:
            weather = self.historical_provider.get_historical(self.location, start, end)

        times = pd.DatetimeIndex(pd.to_datetime(weather[TIMESTAMP], utc=True))
        features = physics_features(self.location, times)
        weather_indexed = weather.set_index(times).join(features, how="left")

        trained_anything = False

        if actual_power_kw is not None:
            power_features = weather_indexed
            # Physics-based power models need dni/dhi to compute their baseline.
            # Measured GHI is far more common than measured DNI/DHI (most WMS
            # setups only have a pyranometer), so derive them via Erbs when
            # only ghi is available - same decomposition forecast_irradiance
            # uses, just applied to real historical ghi instead of a forecast.
            if GHI in power_features.columns and (DNI not in power_features.columns or DHI not in power_features.columns):
                decomposed = pvlib.irradiance.erbs(
                    ghi=power_features[GHI].to_numpy(),
                    zenith=power_features[SOLAR_ZENITH].to_numpy(),
                    datetime_or_doy=times,
                )
                power_features = power_features.assign(
                    dni=decomposed["dni"].to_numpy().clip(min=0),
                    dhi=decomposed["dhi"].to_numpy().clip(min=0),
                )
            self.power_model.fit(power_features, actual_power_kw)
            trained_anything = True

        if actual_ghi is None and GHI in weather.columns:
            actual_ghi = weather[GHI]
        if actual_ghi is not None:
            # Clear-sky GHI is ~0 at night, so actual/clearsky is undefined there;
            # daytime-only rows keep the ratio well-defined for the corrector.
            clear_sky_ghi = weather_indexed[CLEAR_SKY_GHI].to_numpy()
            daytime = clear_sky_ghi > 1.0
            clear_sky_index = pd.Series(
                (actual_ghi.to_numpy()[daytime] / clear_sky_ghi[daytime]).clip(0, 1.5),
                index=times[daytime],
                name="clear_sky_index",
            )
            self.corrector.fit(weather_indexed.loc[daytime], clear_sky_index)
            trained_anything = True

        if not trained_anything:
            raise ValueError(
                "fit() needs either actual_ghi (or a 'ghi' column in weather) to train the "
                "corrector, or actual_power_kw to train the power model - got neither"
            )
        return self

    def _build_features(self, weather: pd.DataFrame, irradiance: pd.DataFrame) -> pd.DataFrame:
        """Combine weather + the (possibly corrected) irradiance forecast + physics
        features into the single frame `power_model.predict()` consumes. The
        irradiance forecast's ghi/dni/dhi take precedence over any raw
        ghi/dni/dhi already present in `weather` (e.g. Open-Meteo's own
        estimate) since it reflects the corrector's adjustment.
        """
        times = pd.DatetimeIndex(pd.to_datetime(irradiance[TIMESTAMP], utc=True))
        weather_indexed = weather.set_index(pd.DatetimeIndex(pd.to_datetime(weather[TIMESTAMP], utc=True)))
        weather_indexed = weather_indexed.drop(columns=[GHI, DNI, DHI], errors="ignore")
        irradiance_indexed = irradiance.set_index(times)[[GHI, DNI, DHI]]
        features = physics_features(self.location, times)
        return weather_indexed.join(irradiance_indexed, how="left").join(features, how="left")
