"""Chronological training and evaluation for demand models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from pricing_engine.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    make_features,
)


@dataclass
class TrainedModels:
    models: dict[str, Pipeline]
    metrics: pd.DataFrame
    train_end: pd.Timestamp


def _preprocessor() -> ColumnTransformer:
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("numeric", numeric, NUMERIC_FEATURES),
        ]
    )


def train_demand_models(data: pd.DataFrame, test_fraction: float = 0.2) -> TrainedModels:
    """Fit Random Forest and XGBoost on earlier dates; score on later dates."""
    if "units_sold" not in data:
        raise ValueError("Training data must include units_sold")
    if not 0.05 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.05 and 0.5")

    ordered = data.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values("date").reset_index(drop=True)
    dates = pd.Index(ordered["date"].drop_duplicates().sort_values())
    split = int(len(dates) * (1 - test_fraction))
    if len(dates) < 2 or split < 1 or split >= len(dates):
        raise ValueError("Not enough distinct dates to create chronological train and test sets")
    test_start = dates[split]
    train = ordered.loc[ordered["date"] < test_start]
    test = ordered.loc[ordered["date"] >= test_start]
    x_train, x_test = make_features(train), make_features(test)
    y_train = train["units_sold"].to_numpy()
    y_test = test["units_sold"].to_numpy()

    estimators = {
        "Random Forest": RandomForestRegressor(
            n_estimators=180, min_samples_leaf=2, max_features=0.9,
            n_jobs=-1, random_state=42,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=220, max_depth=6, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.9, reg_lambda=1.5,
            objective="reg:squarederror", tree_method="hist",
            n_jobs=-1, random_state=42,
        ),
    }
    models: dict[str, Pipeline] = {}
    rows = []
    for name, estimator in estimators.items():
        pipeline = Pipeline([("preprocessor", _preprocessor()), ("model", estimator)])
        pipeline.fit(x_train, y_train)
        predictions = np.maximum(pipeline.predict(x_test), 0)
        models[name] = pipeline
        rows.append(
            {
                "Model": name,
                "MAE (units)": mean_absolute_error(y_test, predictions),
                "RMSE (units)": mean_squared_error(y_test, predictions) ** 0.5,
                "R²": r2_score(y_test, predictions),
            }
        )

    return TrainedModels(
        models=models,
        metrics=pd.DataFrame(rows).sort_values("MAE (units)").reset_index(drop=True),
        train_end=pd.Timestamp(train["date"].max()),
    )
