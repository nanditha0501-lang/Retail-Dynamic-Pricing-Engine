"""Feature preparation shared by both supervised demand models."""

from __future__ import annotations

import pandas as pd

CATEGORICAL_FEATURES = ["product_id", "category"]
NUMERIC_FEATURES = [
    "price",
    "unit_cost",
    "competitor_price",
    "promotion",
    "day_of_week",
    "month",
    "day_of_year",
    "is_weekend",
]


def make_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return model features without changing the caller's input frame."""
    required = {
        "date", "product_id", "category", "price", "unit_cost",
        "competitor_price", "promotion",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(sorted(missing))}")

    features = data[
        ["product_id", "category", "price", "unit_cost", "competitor_price", "promotion"]
    ].copy()
    dates = pd.to_datetime(data["date"])
    features["day_of_week"] = dates.dt.day_of_week.to_numpy()
    features["month"] = dates.dt.month.to_numpy()
    features["day_of_year"] = dates.dt.day_of_year.to_numpy()
    features["is_weekend"] = (dates.dt.day_of_week >= 5).astype(int).to_numpy()
    return features[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
