from __future__ import annotations

import pandas as pd

from pvpredict.correction.base import Corrector


class NoCorrection(Corrector):
    """Default corrector: passes the physical clear-sky baseline through unchanged.

    `predict` always returns a clear-sky index of 1.0 - no cloud/atmosphere
    adjustment is applied. This keeps the zero-training-data path 100%
    deterministic physics (solar position + clear-sky model only); it does
    not use any empirical curve-fit. Forecasts will be clear-sky-optimistic
    until you train `MLCloudCorrector` on real WMS-measured or Open-Meteo
    historical data.
    """

    def fit(self, features: pd.DataFrame, clear_sky_index: pd.Series) -> "NoCorrection":
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=features.index, name="clear_sky_index")
