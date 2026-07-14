import numpy as np
import pandas as pd
import pytest

from pvpredict.correction.ml import MLCloudCorrector
from pvpredict.correction.models import get_model


def _training_frame() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n = 50
    features = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC"),
            "cloud_cover": rng.uniform(0, 100, n),
            "custom_soiling_index": rng.uniform(0, 1, n),
        }
    )
    kt = 1 - 0.5 * (features["cloud_cover"] / 100)
    return features, kt


def test_auto_detects_numeric_feature_columns():
    features, kt = _training_frame()
    corrector = MLCloudCorrector(model=get_model("random_forest", n_estimators=5, random_state=0))
    corrector.fit(features, kt)
    assert set(corrector._fitted_columns) == {"cloud_cover", "custom_soiling_index"}


def test_explicit_feature_columns_are_respected():
    features, kt = _training_frame()
    corrector = MLCloudCorrector(
        model=get_model("random_forest", n_estimators=5, random_state=0),
        feature_columns=["custom_soiling_index"],
    )
    corrector.fit(features, kt)
    assert corrector._fitted_columns == ["custom_soiling_index"]


def test_predict_before_fit_raises():
    corrector = MLCloudCorrector()
    with pytest.raises(RuntimeError):
        corrector.predict(pd.DataFrame({"cloud_cover": [10.0]}))


def test_predict_missing_column_raises():
    features, kt = _training_frame()
    corrector = MLCloudCorrector(model=get_model("random_forest", n_estimators=5, random_state=0))
    corrector.fit(features, kt)
    with pytest.raises(ValueError):
        corrector.predict(pd.DataFrame({"cloud_cover": [10.0]}))


def test_unknown_backend_name_raises():
    with pytest.raises(ValueError):
        get_model("not_a_real_backend")


def test_default_backend_is_lightgbm_and_trains_end_to_end():
    features, kt = _training_frame()
    corrector = MLCloudCorrector()  # no model passed -> defaults to lightgbm
    corrector.fit(features, kt)
    predictions = corrector.predict(features)
    assert len(predictions) == len(features)
    assert predictions.notna().all()
