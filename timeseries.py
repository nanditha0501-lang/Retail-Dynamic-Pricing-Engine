"""Weekly seasonal demand forecast."""

from __future__ import annotations

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def forecast_daily_demand(data: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    """Forecast total daily retail demand with an additive weekly seasonal model."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    daily = (
        data.assign(date=pd.to_datetime(data["date"]))
        .groupby("date")["units_sold"]
        .sum()
        .sort_index()
        .asfreq("D")
    )
    daily = daily.interpolate(limit_direction="both")
    if len(daily) < 14:
        raise ValueError("At least 14 daily observations are required for a weekly forecast")

    model = ExponentialSmoothing(
        daily,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
        initialization_method="estimated",
    ).fit(optimized=True)
    future_dates = pd.date_range(
        daily.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    return pd.DataFrame(
        {
            "date": future_dates,
            "forecast_units": model.forecast(horizon).clip(lower=0).to_numpy(),
        }
    )
