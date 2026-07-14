# ☀️ PvPredict

**Hybrid physical + ML solar irradiance and PV power forecasting — from zero setup to fully trained, in minutes.**

PvPredict combines deterministic physics (pvlib / PVWatts) with optional machine-learning correction layers so you can get a working forecast with a single function call, then progressively improve accuracy by plugging in your own historical data.

---

## Features

- 🔭 **Zero-config forecast** — just give it a location and panel spec; pulls weather from the free [Open-Meteo](https://open-meteo.com/) API automatically
- ⚡ **Physics-first** — PVWatts-based irradiance → POA → cell temperature → DC → AC pipeline, grounded in decades of NREL research
- 🤖 **Optional ML layers** — drop in `MLCloudCorrector` or `MLPowerModel` to learn site-specific corrections from your own metered data
- 🔌 **Pluggable everything** — swap weather providers, correctors, and power models independently
- 📊 **Built-in backtesting** — `mae`, `rmse`, `nrmse` metrics out of the box
- 🐍 **Clean Python API** — no config files, no YAML, just Python dataclasses and a single `Forecaster` facade

---

## Installation

```bash
pip install pvpredict
```

**With XGBoost support** (optional, LightGBM is the default ML backend):
```bash
pip install "pvpredict[xgboost]"
```

**For development:**
```bash
git clone https://github.com/arpanagr21/pvpredict.git
cd pvpredict
pip install -e ".[dev]"
```

---

## Quick Start

Get a 14-day hourly power forecast for any location in under 10 lines:

```python
from pvpredict import Forecaster, Location, PVSystem

# 1. Describe your site
location = Location(latitude=33.45, longitude=-112.07, altitude=331)

# 2. Describe your panels
system = PVSystem(capacity_kw=6.0, tilt=20.0, azimuth=180.0)

# 3. Forecast — pulls live weather from Open-Meteo, no API key needed
forecaster = Forecaster(location, system)
forecast = forecaster.forecast(days=14)

print(forecast.head(24))
# timestamp               ghi    dni    dhi  power_kw
# 2025-07-01 00:00:00+00:00  0.0    0.0    0.0      0.00
# 2025-07-01 01:00:00+00:00  0.0    0.0    0.0      0.00
# ...
# 2025-07-01 13:00:00+00:00  892.1  741.3  120.4    4.87

print(f"Peak power: {forecast['power_kw'].max():.2f} kW")
print(f"Total energy: {forecast['power_kw'].sum():.1f} kWh")
```

---

## Core Concepts

PvPredict is built around four composable pieces:

```
Location + PVSystem
       │
       ▼
WeatherProvider  ──►  Corrector  ──►  PowerModel
(Open-Meteo /          (NoCorrection /    (Physical /
 your own data)         MLCloudCorrector)   ML / PR)
       │                    │                  │
       └────────────────────┴──────────────────┘
                            │
                       Forecaster  ──►  DataFrame
```

| Class | Purpose |
|---|---|
| `Location` | Geographic coordinates (lat, lon, altitude, timezone) |
| `PVSystem` | Panel + inverter spec (capacity, tilt, azimuth, losses) |
| `Forecaster` | Top-level facade — orchestrates all the pieces |
| `OpenMeteoProvider` | Free weather API, no key required |
| `DataFrameProvider` | Wrap your own CSV / DataFrame as a weather source |
| `NoCorrection` | Pure physics, no ML (default) |
| `MLCloudCorrector` | LightGBM/XGBoost cloud correction layer |
| `PhysicalPowerModel` | Deterministic PVWatts (default) |
| `PerformanceRatioPowerModel` | Performance-ratio scaler, calibrate from metered data |
| `MLPowerModel` | Full ML power model trained on metered AC output |

---

## Recipes

### Recipe 1 — Pure physics (default)

No training data needed. Best for a quick sanity check or a new site with no history.

```python
from pvpredict import Forecaster, Location, PVSystem

forecaster = Forecaster(
    location=Location(latitude=51.5, longitude=-0.1, altitude=11),  # London
    system=PVSystem(capacity_kw=4.0, tilt=30.0, azimuth=180.0),
)
df = forecaster.forecast(days=7)
```

---

### Recipe 2 — ML cloud correction

Train an `MLCloudCorrector` on historical irradiance, then use it to improve the forecast.

```python
from datetime import date
from pvpredict import Forecaster, Location, MLCloudCorrector, OpenMeteoProvider, PVSystem

location = Location(latitude=33.45, longitude=-112.07, altitude=331)
system   = PVSystem(capacity_kw=6.0, tilt=20.0, azimuth=180.0)

forecaster = Forecaster(
    location=location,
    system=system,
    weather_provider=OpenMeteoProvider(),
    corrector=MLCloudCorrector(),           # LightGBM by default
)

# Train on last month of Open-Meteo historical data
# (swap historical_provider for a DataFrameProvider if you have real WMS data)
forecaster.fit(start=date(2025, 6, 1), end=date(2025, 6, 30))

forecast = forecaster.forecast(days=14)
```

---

### Recipe 3 — Train from your own metered data

When you have real generation data from an inverter or energy meter:

```python
import pandas as pd
from datetime import date
from pvpredict import DataFrameProvider, Forecaster, Location, MLCloudCorrector, MLPowerModel, OpenMeteoProvider, PVSystem

# Load your historical weather + metered generation
wms_df = pd.read_csv("my_site_data.csv")   # must have 'timestamp', 'ghi', 'temp_air', 'wind_speed'
actual_power = pd.read_csv("metered_kw.csv")["power_kw"]

location = Location(latitude=33.45, longitude=-112.07, altitude=331)
system   = PVSystem(capacity_kw=6.0, tilt=20.0, azimuth=180.0)

forecaster = Forecaster(
    location=location,
    system=system,
    weather_provider=OpenMeteoProvider(),       # for future forecasts
    historical_provider=DataFrameProvider(wms_df),  # your own data for training
    corrector=MLCloudCorrector(),
    power_model=MLPowerModel(),
)

forecaster.fit(
    start=date(2025, 1, 1),
    end=date(2025, 6, 30),
    actual_power_kw=actual_power,
)

forecast = forecaster.forecast(days=14)
```

---

### Recipe 4 — Backtesting

Evaluate your model's accuracy on a held-out period:

```python
from pvpredict import backtest
import pandas as pd

predicted = forecaster.forecast(days=30)["power_kw"]
actual    = pd.Series(...)   # your metered values for the same period

scores = backtest.score(actual, predicted)
print(scores)
# {'mae': 0.31, 'rmse': 0.47, 'nrmse': 0.09}
```

---

## API Reference

### `Location`

```python
Location(
    latitude: float,          # -90 to 90
    longitude: float,         # -180 to 180
    altitude: float = 0.0,    # metres above sea level
    timezone: str = "UTC",    # e.g. "America/Phoenix"
)
```

### `PVSystem`

```python
PVSystem(
    capacity_kw: float,                  # DC nameplate rating (STC), kW
    tilt: float = 20.0,                  # panel tilt from horizontal, degrees
    azimuth: float = 180.0,             # degrees clockwise from north (180 = south)
    losses: float = 0.14,               # fractional system losses (wiring, soiling, etc.)
    temp_coeff_pct_per_c: float = -0.40, # power temp coefficient, %/°C
    inverter_efficiency: float = 0.96,  # nominal inverter efficiency
)
```

### `Forecaster`

```python
Forecaster(
    location: Location,
    system: PVSystem,
    weather_provider: WeatherProvider = OpenMeteoProvider(),
    historical_provider: WeatherProvider = None,  # defaults to weather_provider
    corrector: Corrector = NoCorrection(),
    power_model: PowerModel = PhysicalPowerModel(),
)
```

| Method | Returns | Description |
|---|---|---|
| `.forecast(days=14)` | `pd.DataFrame` | Hourly GHI/DNI/DHI + `power_kw` for next N days |
| `.fit(start, end, actual_ghi, actual_power_kw, weather)` | `Forecaster` | Train corrector and/or power model |

### Output DataFrame columns

| Column | Unit | Description |
|---|---|---|
| `timestamp` | UTC datetime | Hourly interval start |
| `ghi` | W/m² | Global horizontal irradiance (corrected) |
| `dni` | W/m² | Direct normal irradiance |
| `dhi` | W/m² | Diffuse horizontal irradiance |
| `power_kw` | kW | Forecast AC power output |

---

## Requirements

| Package | Min version |
|---|---|
| Python | 3.9+ |
| pvlib | 0.10 |
| pandas | 2.0 |
| numpy | 1.24 |
| scikit-learn | 1.3 |
| lightgbm | 4.0 |
| requests | 2.28 |

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/
```

---

## License

MIT © [arpanagr21](https://github.com/arpanagr21)
