from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Location:
    """Geographic site used for solar position and weather lookups."""

    latitude: float
    longitude: float
    altitude: float = 0.0
    timezone: str = "UTC"

    def __post_init__(self) -> None:
        if not -90 <= self.latitude <= 90:
            raise ValueError(f"latitude must be in [-90, 90], got {self.latitude}")
        if not -180 <= self.longitude <= 180:
            raise ValueError(f"longitude must be in [-180, 180], got {self.longitude}")
