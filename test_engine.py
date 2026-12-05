import unittest

import numpy as np
import pandas as pd

from pricing_engine.data import PRODUCTS, generate_retail_data
from pricing_engine.features import make_features
from pricing_engine.optimizer import optimize_price
from pricing_engine.rl import PRICE_ACTIONS, train_q_learning_policy


class PricingEngineTests(unittest.TestCase):
    def test_synthetic_data_is_reproducible_and_has_expected_shape(self):
        first = generate_retail_data(days=60, seed=7)
        second = generate_retail_data(days=60, seed=7)
        self.assertEqual(len(first), 60 * len(PRODUCTS))
        pd.testing.assert_frame_equal(first, second)
        self.assertTrue((first["units_sold"] >= 0).all())

    def test_features_encode_calendar_and_preserve_rows(self):
        data = generate_retail_data(days=60).head(5)
        features = make_features(data)
        self.assertEqual(len(features), len(data))
        self.assertEqual(features["day_of_week"].tolist(), data["date"].dt.day_of_week.tolist())
        self.assertIn("is_weekend", features)

    def test_optimizer_respects_margin_and_price_ceiling(self):
        class ConstantDemand:
            def predict(self, features):
                return np.full(len(features), 20.0)

        product = PRODUCTS.iloc[0]
        candidates, recommendation = optimize_price(
            ConstantDemand(), product, current_price=80.0, competitor_price=85.0
        )
        self.assertGreaterEqual(candidates["price"].min(), product["unit_cost"] / 0.95)
        self.assertLessEqual(recommendation["recommended_price"], 85.0 * 1.15 + 1e-9)

    def test_q_learning_returns_bounded_action_for_each_state(self):
        policy = train_q_learning_policy(80.0, 34.0, 42.0, -1.5, episodes=5, seed=1)
        self.assertEqual(policy["policy"].shape, (3, 2))
        self.assertTrue(np.isin(policy["actions"], PRICE_ACTIONS).all())
        self.assertGreaterEqual(policy["example_multiplier"], 0.8)
        self.assertLessEqual(policy["example_multiplier"], 1.2)


if __name__ == "__main__":
    unittest.main()
