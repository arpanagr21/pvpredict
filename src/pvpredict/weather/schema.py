"""Canonical column names used by built-in weather providers.

These are conventions, not a hard contract: correctors and the forecast
pipeline only require the columns they specifically depend on (documented on
each class) and pass every other column straight through untouched. That's
what lets a user attach arbitrary extra raw data (soiling sensors, aerosol
optical depth, snow depth, lagged generation, etc.) as additional columns and
select which ones feed the ML corrector via `feature_columns`.
"""

from __future__ import annotations

TIMESTAMP = "timestamp"
TEMP_AIR = "temp_air"
HUMIDITY = "humidity"
CLOUD_COVER = "cloud_cover"
WIND_SPEED = "wind_speed"
PRECIPITATION = "precipitation"
GHI = "ghi"
DNI = "dni"
DHI = "dhi"

REQUIRED_FOR_HEURISTIC = (CLOUD_COVER,)
REQUIRED_FOR_POWER = (TEMP_AIR, WIND_SPEED)
