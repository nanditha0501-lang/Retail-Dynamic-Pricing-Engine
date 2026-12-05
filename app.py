"""Streamlit dashboard for an explainable retail dynamic pricing demo."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from pricing_engine.data import PRODUCTS, generate_retail_data
from pricing_engine.models import train_demand_models
from pricing_engine.optimizer import optimize_price
from pricing_engine.rl import PRICE_ACTIONS, train_q_learning_policy
from pricing_engine.timeseries import forecast_daily_demand


st.set_page_config(page_title="Retail Dynamic Pricing Engine", page_icon="📈", layout="wide")
st.title("Retail Dynamic Pricing Engine")
st.caption("Demand forecasting • constrained price optimization • inventory-aware reinforcement learning")


@st.cache_data
def load_data():
    return generate_retail_data()


@st.cache_resource
def load_models(data: pd.DataFrame):
    return train_demand_models(data)


data = load_data()
product_names = dict(zip(PRODUCTS["product_id"], PRODUCTS["product_name"]))
selected_id = st.sidebar.selectbox(
    "Product", PRODUCTS["product_id"], format_func=lambda value: product_names[value]
)
product = PRODUCTS.loc[PRODUCTS["product_id"] == selected_id].iloc[0]
history = data.loc[data["product_id"] == selected_id].copy()
models = load_models(data)

overview, optimize, learning = st.tabs(
    ["Demand & forecast", "Price optimizer", "Reinforcement learning"]
)

with overview:
    st.subheader("Model performance")
    st.caption(
        f"Holdout evaluation uses later dates; models were trained through "
        f"{models.train_end:%Y-%m-%d}. Synthetic data is provided for demonstration."
    )
    st.dataframe(
        models.metrics.style.format(
            {"MAE (units)": "{:.2f}", "RMSE (units)": "{:.2f}", "R²": "{:.3f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    forecast = forecast_daily_demand(data, horizon=30)
    actual = data.groupby("date", as_index=False)["units_sold"].sum()
    actual["series"] = "Historical"
    forecast["series"] = "30-day forecast"
    chart_data = pd.concat(
        [
            actual.rename(columns={"units_sold": "units"}),
            forecast.rename(columns={"forecast_units": "units"}),
        ],
        ignore_index=True,
    )
    st.plotly_chart(
        px.line(chart_data, x="date", y="units", color="series", title="Portfolio daily units"),
        use_container_width=True,
    )
    st.plotly_chart(
        px.line(history, x="date", y="units_sold", title=f"{product['product_name']} — daily sales"),
        use_container_width=True,
    )

with optimize:
    st.subheader("Optimize for predicted contribution profit")
    model_name = st.selectbox("Demand model", list(models.models))
    latest = history.sort_values("date").iloc[-1]
    controls, _ = st.columns(2)
    with controls:
        current_price = st.number_input(
            "Current price ($)", min_value=0.01, value=float(latest["price"]), step=1.0
        )
        competitor_price = st.number_input(
            "Competitor price ($)", min_value=0.01,
            value=float(latest["competitor_price"]), step=1.0,
        )
        promotion = st.checkbox("Promotion active", value=False)

    try:
        candidates, recommendation = optimize_price(
            models.models[model_name],
            product,
            current_price,
            competitor_price,
            int(promotion),
        )
    except ValueError as error:
        st.error(str(error))
    else:
        first, second, third = st.columns(3)
        first.metric("Recommended price", f"${recommendation['recommended_price']:.2f}")
        second.metric("Predicted daily units", f"{recommendation['predicted_units']:.1f}")
        third.metric(
            "Profit lift vs. nearest candidate",
            f"{recommendation['profit_lift_pct']:.1f}%",
        )
        st.caption(
            "The objective is predicted gross contribution profit (price − unit cost) × units. "
            "The search enforces a 5% minimum margin and caps prices relative to current and competitor prices."
        )
        st.plotly_chart(
            px.line(candidates, x="price", y="profit", markers=True, title="Predicted daily profit by price"),
            use_container_width=True,
        )

with learning:
    st.subheader("Q-learning inventory-aware pricing policy")
    st.write(
        "The agent learns price actions in a stochastic simulator with weekly demand variation, "
        "inventory replenishment, holding costs, and unmet-demand penalties."
    )
    episodes = st.slider("Training episodes", min_value=100, max_value=1000, value=350, step=50)
    if st.button("Train RL pricing policy", type="primary"):
        policy = train_q_learning_policy(
            base_price=float(product["base_price"]),
            unit_cost=float(product["unit_cost"]),
            base_demand=float(product["base_demand"]),
            elasticity=float(product["elasticity"]),
            episodes=episodes,
        )
        st.session_state["rl_policy"] = policy

    policy = st.session_state.get("rl_policy")
    if policy:
        inventory_index = st.selectbox(
            "Inventory state",
            range(3),
            format_func=lambda index: policy["inventory_states"][index],
        )
        demand_index = st.selectbox(
            "Demand state",
            range(2),
            format_func=lambda index: policy["demand_states"][index],
        )
        action_index = int(policy["policy"][inventory_index, demand_index])
        multiplier = float(PRICE_ACTIONS[action_index])
        st.metric(
            "Learned price action for this state",
            f"${float(product['base_price']) * multiplier:.2f}",
            f"{(multiplier - 1) * 100:+.0f}% vs. base price",
        )
        st.metric("Mean reward in last 20 training episodes", f"${policy['mean_reward_last_20']:,.0f}")
        rewards = pd.DataFrame(
            {"episode": range(1, len(policy["episode_rewards"]) + 1), "reward": policy["episode_rewards"]}
        )
        st.plotly_chart(
            px.line(rewards, x="episode", y="reward", title="Simulated cumulative reward per episode"),
            use_container_width=True,
        )
    else:
        st.info("Train the agent to inspect its learned price policy.")

st.divider()
st.caption("Decision support demo only. Validate on clean, representative business data before production use.")
