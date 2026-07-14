"""End-to-end example: forecast irradiance + power for a rooftop system in Phoenix, AZ.

Run with: python examples/quickstart.py
Requires network access (hits the free Open-Meteo API, no key needed).
"""

from pvpredict import Forecaster, Location, PVSystem

location = Location(latitude=33.45, longitude=-112.07, altitude=331)
system = PVSystem(capacity_kw=6.0, tilt=20.0, azimuth=180.0)

forecaster = Forecaster(location, system)  # defaults: Open-Meteo + NoCorrection (pure clear-sky physics)
forecast = forecaster.forecast(days=14)

print(forecast.head(24))
print(f"\n{len(forecast)} hourly rows, peak power: {forecast['power_kw'].max():.2f} kW")
print(f"total forecast energy: {forecast['power_kw'].sum():.1f} kWh")
