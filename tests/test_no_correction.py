import pandas as pd
import pytest

from pvpredict.correction.no_correction import NoCorrection


def test_predict_always_returns_one():
    corrector = NoCorrection()
    features = pd.DataFrame({"cloud_cover": [0.0, 50.0, 100.0]})
    kt = corrector.predict(features)
    assert (kt == 1.0).all()


def test_fit_is_a_noop_and_returns_self():
    corrector = NoCorrection()
    assert corrector.fit(pd.DataFrame(), pd.Series(dtype=float)) is corrector


def test_predict_does_not_require_any_specific_columns():
    corrector = NoCorrection()
    kt = corrector.predict(pd.DataFrame(index=[0, 1, 2]))
    assert kt.tolist() == pytest.approx([1.0, 1.0, 1.0])
