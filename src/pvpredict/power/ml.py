from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from pvpredict._features import resolve_feature_columns
from pvpredict.correction.models import Estimator, get_model
from pvpredict.power.base import PowerModel
from pvpredict.weather.schema import TIMESTAMP


class MLPowerModel(PowerModel):
    """Trainable power model: learns weather + irradiance + physics -> actual
    power directly, bypassing the physics power-conversion equations entirely.

    Unlike `PhysicalPowerModel`, this can absorb site-specific effects a
    generic physics model can't know about - inverter clipping, real
    shading/soiling, degradation - straight from your metered generation
    data. The trade-off: it's specific to the system it's trained on and
    won't transfer to a different site (its output scales with that site's
    capacity, orientation, etc., all baked into the training data rather
    than represented explicitly). Needs a reasonable amount of your own
    generation history to learn well - see `PerformanceRatioPowerModel` for
    an alternative that leans on the physics baseline more and needs less
    data, at the cost of struggling with hard, non-multiplicative effects
    like inverter clipping.

    Defaults to LightGBM, same as `MLCloudCorrector`. Predictions are
    clipped to `[0, capacity_kw]` if given, since this model has no
    physical ceiling built in the way the physics-based pipeline does.
    """

    def __init__(
        self,
        model: Estimator | None = None,
        feature_columns: Sequence[str] | None = None,
        capacity_kw: float | None = None,
    ):
        self.model = model if model is not None else get_model("lightgbm")
        self.feature_columns = list(feature_columns) if feature_columns is not None else None
        self.capacity_kw = capacity_kw
        self._fitted_columns: list[str] | None = None

    def fit(self, features: pd.DataFrame, actual_power_kw: pd.Series) -> "MLPowerModel":
        columns = resolve_feature_columns(features, self.feature_columns, exclude={TIMESTAMP})
        self.model.fit(features[columns].to_numpy(), actual_power_kw.to_numpy())
        self._fitted_columns = columns
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        if self._fitted_columns is None:
            raise RuntimeError("MLPowerModel must be fit() before predict()")
        missing = set(self._fitted_columns) - set(features.columns)
        if missing:
            raise ValueError(
                f"features are missing columns required by the fitted model: {sorted(missing)}"
            )
        predictions = self.model.predict(features[self._fitted_columns].to_numpy())
        upper = self.capacity_kw if self.capacity_kw is not None else np.inf
        predictions = np.clip(predictions, 0, upper)
        return pd.Series(predictions, index=features.index, name="power_kw")
