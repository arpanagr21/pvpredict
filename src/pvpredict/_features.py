from __future__ import annotations

from typing import Sequence

import pandas as pd


def resolve_feature_columns(
    features: pd.DataFrame, feature_columns: Sequence[str] | None, exclude: frozenset[str]
) -> list[str]:
    """Shared column-selection logic for `MLCloudCorrector` and `MLPowerModel`.

    Explicit `feature_columns` wins if given (and must all be present).
    Otherwise every numeric column not in `exclude` is used automatically.
    """
    if feature_columns is not None:
        missing = set(feature_columns) - set(features.columns)
        if missing:
            raise ValueError(f"feature_columns not present in features: {sorted(missing)}")
        return list(feature_columns)

    auto_columns = [
        column for column in features.select_dtypes(include="number").columns if column not in exclude
    ]
    if not auto_columns:
        raise ValueError("no numeric feature columns found in features; pass feature_columns explicitly")
    return auto_columns
