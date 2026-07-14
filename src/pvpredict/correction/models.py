"""Registry of ML backends usable by `MLCloudCorrector`.

Switch backends by name instead of importing/wiring each library yourself:

    from pvpredict.correction import MLCloudCorrector, get_model
    corrector = MLCloudCorrector(get_model("xgboost", n_estimators=300))

`lightgbm` is the default/recommended backend (`MLCloudCorrector()` uses it
out of the box) and is a core dependency. On macOS it additionally requires
the `libomp` system library (`brew install libomp`) - pip alone can't
provide that, so a missing-libomp failure is a separate, common gotcha from
a missing Python package. `xgboost` remains an optional extra
(`pip install pvpredict[xgboost]`), imported lazily so it's never required.
"""

from __future__ import annotations

from typing import Any, Protocol


class Estimator(Protocol):
    """The sklearn-style interface every backend must satisfy."""

    def fit(self, X: Any, y: Any) -> Any: ...
    def predict(self, X: Any) -> Any: ...


def get_model(name: str, **params: Any) -> Estimator:
    """Construct a regression estimator by name.

    Supported names: "lightgbm" (default/recommended), "xgboost",
    "sklearn_gbm", "random_forest". Extra keyword arguments are forwarded to
    the estimator's constructor.
    """
    builder = _REGISTRY.get(name)
    if builder is None:
        raise ValueError(f"unknown model backend {name!r}, expected one of {sorted(_REGISTRY)}")
    return builder(**params)


def _lightgbm(**params: Any) -> Estimator:
    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:
        raise ImportError(
            "lightgbm is a core dependency but isn't importable - reinstall with "
            "pip install lightgbm"
        ) from exc
    except OSError as exc:
        raise OSError(
            "lightgbm's native library failed to load. On macOS this almost always means "
            "the libomp system library is missing: run `brew install libomp` and retry. "
            f"Original error: {exc}"
        ) from exc

    params.setdefault("verbose", -1)
    return LGBMRegressor(**params)


def _xgboost(**params: Any) -> Estimator:
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "xgboost backend requires the 'xgboost' extra: pip install 'pvpredict[xgboost]'"
        ) from exc

    return XGBRegressor(**params)


def _sklearn_gbm(**params: Any) -> Estimator:
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(**params)


def _random_forest(**params: Any) -> Estimator:
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(**params)


_REGISTRY = {
    "lightgbm": _lightgbm,
    "xgboost": _xgboost,
    "sklearn_gbm": _sklearn_gbm,
    "random_forest": _random_forest,
}
