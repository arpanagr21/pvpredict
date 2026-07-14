from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class PowerModel(ABC):
    """Converts a features frame (weather + irradiance + physics) into AC power (kW).

    Mirrors `Corrector`: swap between a deterministic implementation and a
    trained one without changing `Forecaster` or anything else that calls it.
    """

    @abstractmethod
    def fit(self, features: pd.DataFrame, actual_power_kw: pd.Series) -> "PowerModel":
        """Fit on historical features and observed AC power (kW). Returns self."""

    @abstractmethod
    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Predict AC power (kW) for each row of `features`."""
