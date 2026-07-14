from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PVSystem:
    """PV array + inverter specification for converting irradiance to AC power.

    Defaults follow NREL's PVWatts conventions so the system is usable with only
    a capacity figure.
    """

    capacity_kw: float
    """DC nameplate (STC) rating of the array, in kW."""

    tilt: float = 20.0
    """Panel tilt from horizontal, in degrees."""

    azimuth: float = 180.0
    """Panel azimuth, degrees clockwise from north (180 = south-facing)."""

    losses: float = 0.14
    """Fractional system losses (wiring, soiling, mismatch, availability, etc.)."""

    temp_coeff_pct_per_c: float = -0.40
    """Power temperature coefficient, %/°C above 25°C cell temperature (typically negative)."""

    inverter_efficiency: float = 0.96
    """Nominal inverter AC conversion efficiency."""

    def __post_init__(self) -> None:
        if self.capacity_kw <= 0:
            raise ValueError(f"capacity_kw must be positive, got {self.capacity_kw}")
        if not 0 <= self.tilt <= 90:
            raise ValueError(f"tilt must be in [0, 90], got {self.tilt}")
        if not 0 <= self.azimuth <= 360:
            raise ValueError(f"azimuth must be in [0, 360], got {self.azimuth}")
        if not 0 <= self.losses < 1:
            raise ValueError(f"losses must be in [0, 1), got {self.losses}")

    @property
    def gamma_pdc(self) -> float:
        """Temperature coefficient as a fraction per °C (PVWatts `gamma_pdc`)."""
        return self.temp_coeff_pct_per_c / 100.0
