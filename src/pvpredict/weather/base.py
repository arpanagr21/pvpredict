from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd

from pvpredict.location import Location
from pvpredict.weather.schema import TIMESTAMP


class WeatherProvider(ABC):
    """Source of weather (and optionally other raw) data, indexed by timestamp.

    Implementations only need to guarantee the `timestamp` column plus
    whatever columns downstream correctors/models are told to rely on.
    Extra columns are passed through unchanged, so a provider can carry any
    site-specific raw data a user wants to feed into an ML corrector.
    """

    @abstractmethod
    def get_forecast(self, location: Location, days: int) -> pd.DataFrame:
        """Return a forecast DataFrame covering `days` days from now."""

    @abstractmethod
    def get_historical(self, location: Location, start: date, end: date) -> pd.DataFrame:
        """Return historical hourly data for `location` between start and end (inclusive)."""


class DataFrameProvider(WeatherProvider):
    """Wraps a user-supplied DataFrame as a WeatherProvider.

    Use this to bring your own weather/raw data (a CSV you already loaded,
    an internal telemetry feed, etc.) into the forecasting pipeline without
    writing a provider subclass. The DataFrame must have a `timestamp`
    column (or a DatetimeIndex) and is otherwise unrestricted - keep every
    column you want available to a corrector's `feature_columns`.

    `get_forecast`/`get_historical` both just return the relevant time slice
    of the underlying frame; location is ignored (the frame is assumed to
    already be site-specific).
    """

    def __init__(self, data: pd.DataFrame):
        frame = data.copy()
        if TIMESTAMP not in frame.columns:
            if isinstance(frame.index, pd.DatetimeIndex):
                frame = frame.reset_index(names=TIMESTAMP)
            else:
                raise ValueError(
                    f"DataFrameProvider requires a '{TIMESTAMP}' column or a DatetimeIndex"
                )
        frame[TIMESTAMP] = pd.to_datetime(frame[TIMESTAMP], utc=True)
        self._data = frame.sort_values(TIMESTAMP).reset_index(drop=True)

    def get_forecast(self, location: Location, days: int) -> pd.DataFrame:
        """Return the first `days` days of the wrapped frame.

        The frame is taken at face value as "the forecast" (there's no
        real-world clock to anchor "now" to for arbitrary user data), so
        this starts from the frame's earliest timestamp rather than the
        actual current time.
        """
        if not len(self._data):
            return self._data.copy()
        start = self._data[TIMESTAMP].iloc[0]
        cutoff = start + pd.Timedelta(days=days)
        return self._data[
            (self._data[TIMESTAMP] >= start) & (self._data[TIMESTAMP] <= cutoff)
        ].reset_index(drop=True)

    def get_historical(self, location: Location, start: date, end: date) -> pd.DataFrame:
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
        return self._data[
            (self._data[TIMESTAMP] >= start_ts) & (self._data[TIMESTAMP] < end_ts)
        ].reset_index(drop=True)
