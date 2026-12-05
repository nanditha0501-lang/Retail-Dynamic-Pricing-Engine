"""A tabular Q-learning agent for constrained inventory-aware pricing."""

from __future__ import annotations

import numpy as np

PRICE_ACTIONS = np.array([0.80, 0.90, 1.00, 1.10, 1.20])
INVENTORY_STATES = ("Low", "Medium", "High")
DEMAND_STATES = ("Low", "High")


def _state(inventory: float, capacity: float, demand_is_high: bool) -> tuple[int, int]:
    ratio = inventory / max(capacity, 1e-9)
    inventory_state = 0 if ratio < 0.25 else (1 if ratio < 0.65 else 2)
    return inventory_state, int(demand_is_high)


def train_q_learning_policy(
    base_price: float,
    unit_cost: float,
    base_demand: float,
    elasticity: float,
    episodes: int = 350,
    seed: int = 42,
) -> dict:
    """Learn a price action per inventory/demand state in a stochastic retail simulator."""
    if min(base_price, base_demand, episodes) <= 0 or unit_cost < 0:
        raise ValueError("Prices and demand must be positive; episodes must be positive")
    if not 0 < unit_cost < base_price:
        raise ValueError("unit_cost must be below base_price")

    rng = np.random.default_rng(seed)
    capacity = max(base_demand * 2.2, 1.0)
    replenishment = base_demand * 0.55
    q_values = np.zeros((len(INVENTORY_STATES), len(DEMAND_STATES), len(PRICE_ACTIONS)))
    episode_rewards: list[float] = []

    for _ in range(episodes):
        inventory = capacity
        total_reward = 0.0
        for day in range(56):
            demand_is_high = (day % 7) in (4, 5, 6)
            state = _state(inventory, capacity, demand_is_high)
            epsilon = max(0.04, 0.30 * (1.0 - _ / episodes))
            if rng.random() < epsilon:
                action = int(rng.integers(len(PRICE_ACTIONS)))
            else:
                action = int(np.argmax(q_values[state]))

            price = min(base_price * PRICE_ACTIONS[action], base_price * 1.20)
            mean_demand = (
                base_demand * (1.15 if demand_is_high else 0.92)
                * (price / base_price) ** elasticity
            )
            demand = int(rng.poisson(max(mean_demand, 0.1)))
            sold = min(inventory, demand)
            leftover = inventory - sold
            reward = (
                (price - unit_cost) * sold
                - 0.015 * unit_cost * leftover
                - 0.18 * unit_cost * max(demand - sold, 0)
            )
            inventory = min(capacity, leftover + replenishment)
            next_state = _state(inventory, capacity, demand_is_high)
            next_best = float(np.max(q_values[next_state]))
            q_values[state + (action,)] += 0.12 * (
                reward + 0.88 * next_best - q_values[state + (action,)]
            )
            total_reward += reward
        episode_rewards.append(total_reward)

    inventory_state = _state(capacity * 0.7, capacity, False)[0]
    demand_state = 0
    action = int(np.argmax(q_values[inventory_state, demand_state]))
    return {
        "q_values": q_values,
        "actions": PRICE_ACTIONS.copy(),
        "inventory_states": INVENTORY_STATES,
        "demand_states": DEMAND_STATES,
        "policy": q_values.argmax(axis=2),
        "example_multiplier": float(PRICE_ACTIONS[action]),
        "mean_reward_last_20": float(np.mean(episode_rewards[-20:])),
        "episode_rewards": episode_rewards,
    }
