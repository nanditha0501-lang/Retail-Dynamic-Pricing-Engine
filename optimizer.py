"""Price search using the trained demand model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricing_engine.features import make_features


def optimize_price(
    model,
    product: pd.Series | dict,
    current_price: float,
    competitor_price: float,
    promotion: int = 0,
    min_margin: float = 0.05,
    max_price_ratio: float = 1.25,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate feasible price points and maximize predicted contribution profit."""
    cost = float(product["unit_cost"])
    floor = cost / (1.0 - min_margin)
    lower = max(floor, current_price * 0.75)
    upper = min(current_price * max_price_ratio, competitor_price * 1.15)
    if upper < lower:
        raise ValueError("No feasible price range satisfies the margin and price constraints")

    lower_cents = np.ceil((lower - 1e-9) * 100) / 100
    upper_cents = np.floor((upper + 1e-9) * 100) / 100
    if upper_cents < lower_cents:
        raise ValueError("No feasible cent-level price satisfies the margin and price constraints")
    candidates = np.unique(np.round(np.linspace(lower_cents, upper_cents, 31), 2))
    inputs = pd.DataFrame(
        {
            "date": [pd.Timestamp.today().normalize()] * len(candidates),
            "product_id": [product["product_id"]] * len(candidates),
            "category": [product["category"]] * len(candidates),
            "price": candidates,
            "unit_cost": [cost] * len(candidates),
            "competitor_price": [competitor_price] * len(candidates),
            "promotion": [int(promotion)] * len(candidates),
        }
    )
    demand = np.maximum(model.predict(make_features(inputs)), 0)
    results = pd.DataFrame(
        {
            "price": candidates,
            "predicted_units": demand,
            "revenue": candidates * demand,
            "profit": (candidates - cost) * demand,
        }
    )
    best = results.loc[results["profit"].idxmax()]
    current_idx = (results["price"] - current_price).abs().idxmin()
    current = results.loc[current_idx]
    summary = {
        "recommended_price": float(best["price"]),
        "predicted_units": float(best["predicted_units"]),
        "predicted_profit": float(best["profit"]),
        "current_price_profit": float(current["profit"]),
        "profit_lift_pct": float(
            100 * (best["profit"] - current["profit"]) / max(abs(current["profit"]), 1e-6)
        ),
    }
    return results, summary
