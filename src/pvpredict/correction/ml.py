from __future__ import annotations

from typing import Sequence

import pandas as pd

from pvpredict._features import resolve_feature_columns
from pvpredict.correction.base import Corrector
from pvpredict.correction.models import Estimator, get_model
from pvpredict.weather.schema import TIMESTAMP


class MLCloudCorrector(Corrector):
    """Trainable corrector: any sklearn-API estimator predicts the clear-sky index.

    Wraps any object with `.fit(X, y)`/`.predict(X)` - `pvpredict.correction.get_model`
    provides ready-made backends ("lightgbm", "xgboost", "sklearn_gbm",
    "random_forest"), or pass your own estimator directly. Defaults to
    LightGBM (this library's primary/recommended backend); on macOS it
    needs the `libomp` system library (`brew install libomp`) in addition to
    the pip package, which is a core dependency.

    By default all numeric columns of the features you pass to `fit` become
    model inputs - nothing here restricts which columns those are. Pass
    `feature_columns` to pin down an explicit, reproducible input set.

    This class doesn't enforce data provenance, but for verifiable results
    stick to columns from one of three places: values computed by
    `physical.features.physics_features` (deterministic, always merged in
    automatically by `Forecaster`), fields measured by your own weather
    monitoring station (WMS), or fields from `OpenMeteoProvider`. Feeding in
    unverified raw data (an untested sensor, a guessed proxy) undermines the
    "is this dependable" case for the whole forecast, even though nothing
    in the code stops you from doing it.
    """

    def __init__(self, model: Estimator | None = None, feature_columns: Sequence[str] | None = None):
        self.model = model if model is not None else get_model("lightgbm")
        self.feature_columns = list(feature_columns) if feature_columns is not None else None
        self._fitted_columns: list[str] | None = None

    def fit(self, features: pd.DataFrame, clear_sky_index: pd.Series) -> "MLCloudCorrector":
        columns = self._resolve_columns(features)
        self.model.fit(features[columns].to_numpy(), clear_sky_index.to_numpy())
        self._fitted_columns = columns
        return self

    def predict(self, features: pd.DataFrame) -> pd.Series:
        if self._fitted_columns is None:
            raise RuntimeError("MLCloudCorrector must be fit() before predict()")
        missing = set(self._fitted_columns) - set(features.columns)
        if missing:
            raise ValueError(
                f"features are missing columns required by the fitted model: {sorted(missing)}"
            )
        predictions = self.model.predict(features[self._fitted_columns].to_numpy())
        return pd.Series(predictions, index=features.index, name="clear_sky_index")

    def _resolve_columns(self, features: pd.DataFrame) -> list[str]:
        return resolve_feature_columns(features, self.feature_columns, exclude={TIMESTAMP})
