"""Example: train an ML corrector on your own historical data (e.g. a WMS export),
then forecast the future from a separate live source (Open-Meteo).

Run with: python examples/train_ml_corrector.py
Requires network access.
"""

from datetime import date

from pvpredict import Forecaster, Location, MLCloudCorrector, OpenMeteoProvider, PVSystem

location = Location(latitude=33.45, longitude=-112.07, altitude=331)
system = PVSystem(capacity_kw=6.0, tilt=20.0, azimuth=180.0)

# LightGBM is the default backend - no model argument needed. To use a different
# backend: MLCloudCorrector(model=get_model("xgboost", n_estimators=300)), which
# needs the optional extra: pip install pvpredict[xgboost].
corrector = MLCloudCorrector()

forecaster = Forecaster(
    location,
    system,
    weather_provider=OpenMeteoProvider(),  # used by forecast() - needs to predict the future
    historical_provider=OpenMeteoProvider(),  # swap for e.g. DataFrameProvider(your_wms_df)
    corrector=corrector,
)

# Open-Meteo's historical archive includes its own `ghi` estimate, used here as the
# training target since we have no real ground-truth generation data yet. Pass your
# own `actual_ghi=` (e.g. irradiance backed out from metered generation) for a real fit.
forecaster.fit(start=date(2025, 6, 1), end=date(2025, 6, 30))

forecast = forecaster.forecast(days=14)
print(forecast.head(24))
