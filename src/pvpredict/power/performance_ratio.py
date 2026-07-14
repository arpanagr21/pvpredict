from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from pvpredict._features import resolve_feature_columns
from pvpredict.correction.models import Estimator, get_model
from pvpredict.power.base import PowerModel
from pvpredict.power.physical import PhysicalPowerModel
from pvpredict.weather.schema import TIMESTAMP


class PerformanceRatioPowerModel(PowerModel):
    """Predicts a performance-ratio factor (actual power / physics-predicted
    power) and applies it to the physical baseline, instead of predicting
    power directly.

    This is the same trick `MLCloudCorrector` uses for irradiance
    (`clear_sky_index = actual / clear_sky_ghi`), one stage later: the
    physics baseline (`PhysicalPowerModel`, using this plant's own capacity/
    tilt/azimuth) already accounts for hardware differences, so the leftover
    factor is a normalized "what fraction of expected performance did we
    get" - roughly comparable across plants, unlike a raw kW prediction
    which is locked to one plant's capacity. In the solar industry this
    factor is literally called the Performance Ratio (PR).

    Recommended as the default choice for a trainable power model: the
    model only has to learn a residual in a narrow, bounded band (typically
    ~0.7-1.0) rather than the full shape of "power vs. time vs. weather"
    from scratch, so it needs less data and is far less prone to
    off-distribution nonsense than `MLPowerModel`. It struggles more with
    hard, non-multiplicative effects (e.g. inverter clipping at a ceiling) -
    include a feature like "physics power near rated capacity" if that's a
    concern for your system.

    To pool training data across multiple plants: compute each plant's
    factor separately (each with its own `PhysicalPowerModel`, since each
    plant has different capacity/tilt/azimuth), concatenate the resulting
    (features, factor) pairs, and fit one shared `model` on the combined
    set - then wrap that trained model in a separate
    `PerformanceRatioPowerModel` per plant (same `model`, each plant's own
    `physical_model`) for prediction.
    """

    def __init__(
        self,
        physical_model: PhysicalPowerModel,
        model: Estimator | None = None,
        feature_columns: Sequence[str] | None = None,
    ):
        self.physical_model = physical_model
        self.model = model if model is not None else get_model("lightgbm")
        self.feature_columns = list(feature_columns) if feature_columns is not None else None
        self._fitted_columns: list[str] | None = None

    def fit(self, features: pd.DataFrame, actual_power_kw: pd.Series) -> "PerformanceRatioPowerModel":
        physics_power = self.physical_model.predict(features).to_numpy()

        # Factor is undefined where the physics baseline is ~0 (night); drop those rows.
        producing = physics_power > 0.01
        factor = (actual_power_kw.to_numpy()[producing] / physics_power[producing]).clip(0, 1.5)

        columns = resolve_feature_columns(features, self.feature_columns, exclude={TIMESTAMP})
        self.model.fit(features.loc[producing, columns].to_numpy(), factor)
        self._fitted_columns = columns
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        if self._fitted_columns is None:
            raise RuntimeError("PerformanceRatioPowerModel must be fit() before predict()")
        missing = set(self._fitted_columns) - set(features.columns)
        if missing:
            raise ValueError(
                f"features are missing columns required by the fitted model: {sorted(missing)}"
            )

        physics_power = self.physical_model.predict(features).to_numpy()
        factor = np.clip(self.model.predict(features[self._fitted_columns].to_numpy()), 0, 1.5)
        predicted = (physics_power * factor).clip(min=0)
        return pd.Series(predicted, index=features.index, name="power_kw")
