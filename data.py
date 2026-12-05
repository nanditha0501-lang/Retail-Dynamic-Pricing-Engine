"""Synthetic retail data used by the demo and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


PRODUCTS = pd.DataFrame(
    [
        {"product_id": "P-1001", "product_name": "Wireless Headphones", "category": "Electronics", "base_price": 79.99, "unit_cost": 34.00, "base_demand": 42.0, "elasticity": -1.65},
        {"product_id": "P-1002", "product_name": "Smart Watch", "category": "Electronics", "base_price": 129.99, "unit_cost": 62.00, "base_demand": 27.0, "elasticity": -1.35},
        {"product_id": "P-1003", "product_name": "Coffee Maker", "category": "Home", "base_price": 64.99, "unit_cost": 29.00, "base_demand": 35.0, "elasticity": -1.10},
        {"product_id": "P-1004", "product_name": "Running Shoes", "category": "Apparel", "base_price": 89.99, "unit_cost": 38.00, "base_demand": 31.0, "elasticity": -1.45},
        {"product_id": "P-1005", "product_name": "Cotton T-Shirt", "category": "Apparel", "base_price": 24.99, "unit_cost": 8.00, "base_demand": 74.0, "elasticity": -1.80},
        {"product_id": "P-1006", "product_name": "Desk Lamp", "category": "Home", "base_price": 39.99, "unit_cost": 15.00, "base_demand": 39.0, "elasticity": -1.20},
    ]
)


def generate_retail_data(days: int = 730, seed: int = 42) -> pd.DataFrame:
    """Create reproducible daily product, price, competitor, promotion, and sales data."""
    if days < 60:
        raise ValueError("days must be at least 60 to represent weekly and annual patterns")

    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    frames: list[pd.DataFrame] = []

    for product in PRODUCTS.to_dict(orient="records"):
        day_index = np.arange(days)
        weekend = (dates.day_of_week >= 5).astype(float)
        annual = 1.0 + 0.16 * np.sin(2 * np.pi * dates.day_of_year.to_numpy() / 365.25)
        promo = rng.binomial(1, 0.11, size=days)
        price = product["base_price"] * (
            1.0 + 0.035 * np.sin(2 * np.pi * day_index / 31.0) - 0.10 * promo
            + rng.normal(0.0, 0.018, size=days)
        )
        competitor_price = product["base_price"] * (
            1.02 + rng.normal(0.0, 0.045, size=days)
        )
        seasonal_demand = product["base_demand"] * annual * (1.0 + 0.13 * weekend)
        price_effect = np.maximum(price / product["base_price"], 0.1) ** product["elasticity"]
        competitor_effect = np.clip(
            (competitor_price / price) ** 0.35, 0.75, 1.3
        )
        mean_demand = seasonal_demand * price_effect * competitor_effect * (1.0 + 0.12 * promo)
        units_sold = rng.poisson(np.maximum(mean_demand, 0.1))

        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "product_id": product["product_id"],
                    "product_name": product["product_name"],
                    "category": product["category"],
                    "price": np.round(price, 2),
                    "unit_cost": product["unit_cost"],
                    "competitor_price": np.round(competitor_price, 2),
                    "promotion": promo,
                    "units_sold": units_sold,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)
