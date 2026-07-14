from __future__ import annotations

import numpy as np
import pandas as pd


def mae(actual: pd.Series, predicted: pd.Series) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(actual.to_numpy() - predicted.to_numpy())))


def rmse(actual: pd.Series, predicted: pd.Series) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((actual.to_numpy() - predicted.to_numpy()) ** 2)))


def nrmse(actual: pd.Series, predicted: pd.Series) -> float:
    """RMSE normalized by the mean of `actual` (dimensionless, comparable across sites)."""
    mean_actual = actual.mean()
    if mean_actual == 0:
        raise ValueError("cannot compute nRMSE when mean(actual) is 0")
    return rmse(actual, predicted) / mean_actual


def score(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Convenience bundle of MAE/RMSE/nRMSE for `actual` vs `predicted`."""
    return {"mae": mae(actual, predicted), "rmse": rmse(actual, predicted), "nrmse": nrmse(actual, predicted)}
