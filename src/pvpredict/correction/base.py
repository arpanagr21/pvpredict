from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Corrector(ABC):
    """Turns weather (and other raw data) features into a clear-sky index.

    The clear-sky index `kt = actual_ghi / clearsky_ghi` scales the physical
    clear-sky baseline down to a realistic forecast. Every corrector shares
    this interface so `Forecaster` can swap between a zero-training heuristic
    and a trained ML model without any other code changing.
    """

    @abstractmethod
    def fit(self, features: pd.DataFrame, clear_sky_index: pd.Series) -> "Corrector":
        """Fit on historical features and observed clear-sky index. Returns self."""

    @abstractmethod
    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Predict the clear-sky index for each row of `features`."""
