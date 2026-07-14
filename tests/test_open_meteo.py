from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd

from pvpredict.weather.open_meteo import OpenMeteoProvider
from pvpredict.weather.schema import CLOUD_COVER, TEMP_AIR, TIMESTAMP

_FAKE_RESPONSE = {
    "hourly": {
        "time": ["2026-06-01T00:00", "2026-06-01T01:00"],
        "temperature_2m": [20.1, 19.8],
        "relative_humidity_2m": [40, 42],
        "cloud_cover": [10, 15],
        "wind_speed_10m": [3.2, 3.5],
        "precipitation": [0.0, 0.0],
        "shortwave_radiation": [0.0, 0.0],
        "direct_normal_irradiance": [0.0, 0.0],
        "diffuse_radiation": [0.0, 0.0],
    }
}


def _mock_response():
    response = MagicMock()
    response.json.return_value = _FAKE_RESPONSE
    response.raise_for_status.return_value = None
    return response


def test_get_forecast_parses_hourly_fields(phoenix):
    provider = OpenMeteoProvider()
    with patch.object(provider._session, "get", return_value=_mock_response()) as mock_get:
        result = provider.get_forecast(phoenix, days=2)

    assert mock_get.call_args.kwargs["params"]["forecast_days"] == 2
    assert list(result[TIMESTAMP]) == list(pd.to_datetime(_FAKE_RESPONSE["hourly"]["time"], utc=True))
    assert result[TEMP_AIR].tolist() == [20.1, 19.8]
    assert result[CLOUD_COVER].tolist() == [10, 15]


def test_get_historical_uses_archive_endpoint(phoenix):
    provider = OpenMeteoProvider()
    with patch.object(provider._session, "get", return_value=_mock_response()) as mock_get:
        provider.get_historical(phoenix, date(2026, 1, 1), date(2026, 1, 2))

    called_url = mock_get.call_args.args[0]
    assert "archive-api.open-meteo.com" in called_url


def test_invalid_forecast_days_raises(phoenix):
    provider = OpenMeteoProvider()
    import pytest

    with pytest.raises(ValueError):
        provider.get_forecast(phoenix, days=30)
