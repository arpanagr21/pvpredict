from __future__ import annotations

from datetime import date

import pandas as pd
import requests

from pvpredict.location import Location
from pvpredict.weather.base import WeatherProvider
from pvpredict.weather.schema import (
    CLOUD_COVER,
    DHI,
    DNI,
    GHI,
    HUMIDITY,
    PRECIPITATION,
    TEMP_AIR,
    TIMESTAMP,
    WIND_SPEED,
)

_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"

_HOURLY_FIELDS = (
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
)

_FIELD_MAP = {
    "temperature_2m": TEMP_AIR,
    "relative_humidity_2m": HUMIDITY,
    "cloud_cover": CLOUD_COVER,
    "wind_speed_10m": WIND_SPEED,
    "precipitation": PRECIPITATION,
    "shortwave_radiation": GHI,
    "direct_normal_irradiance": DNI,
    "diffuse_radiation": DHI,
}


class OpenMeteoProvider(WeatherProvider):
    """Default WeatherProvider backed by the free Open-Meteo API (no API key required).

    Uses the forecast endpoint (up to 16 days ahead) for `get_forecast` and the
    historical archive endpoint for `get_historical` - the same field set is
    available from both, which keeps features consistent between training and
    inference.
    """

    def __init__(self, session: requests.Session | None = None, timeout: float = 30.0):
        self._session = session or requests.Session()
        self._timeout = timeout

    def get_forecast(self, location: Location, days: int) -> pd.DataFrame:
        if not 1 <= days <= 16:
            raise ValueError(f"Open-Meteo forecast supports 1-16 days, got {days}")
        params = {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "hourly": ",".join(_HOURLY_FIELDS),
            "forecast_days": days,
            "timezone": "UTC",
        }
        payload = self._request(_FORECAST_URL, params)
        return self._parse(payload)

    def get_historical(self, location: Location, start: date, end: date) -> pd.DataFrame:
        params = {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "hourly": ",".join(_HOURLY_FIELDS),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "timezone": "UTC",
        }
        payload = self._request(_HISTORICAL_URL, params)
        return self._parse(payload)

    def _request(self, url: str, params: dict) -> dict:
        response = self._session.get(url, params=params, timeout=self._timeout)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _parse(payload: dict) -> pd.DataFrame:
        hourly = payload.get("hourly", {})
        if "time" not in hourly:
            raise ValueError(f"unexpected Open-Meteo response, missing 'hourly.time': {payload}")

        data = {TIMESTAMP: pd.to_datetime(hourly["time"], utc=True)}
        for source_field, column in _FIELD_MAP.items():
            if source_field in hourly:
                data[column] = hourly[source_field]

        return pd.DataFrame(data)
