# Retail Dynamic Pricing Engine

A runnable decision-support demo for retail and e-commerce pricing. It combines:

- **Random Forest and XGBoost** demand prediction, evaluated on a chronological holdout.
- **Price optimization** that searches feasible prices and maximizes predicted gross contribution profit.
- **Time-series forecasting** with a weekly seasonal Holt-Winters model.
- **Q-learning** in an inventory-aware pricing simulator with holding and unmet-demand costs.

The app starts with reproducible synthetic daily data for six example products. It is intended for exploration, not production decisions; replace the demo data with validated business data before deployment.

## Run locally

Python 3.10 or later is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The first run trains both demand models.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Bring your own data

`generate_retail_data()` returns daily product rows with `date`, `product_id`, `category`, `price`, `unit_cost`, `competitor_price`, `promotion`, and `units_sold`. To train the supervised models, provide the same columns and observed `units_sold`; the date column should contain enough history for the selected chronological holdout. Keep future-only fields out of training data to avoid leakage.

The optimizer enforces a 5% margin floor and restricts candidate prices to 75–125% of the current price, capped at 115% of competitor price. The RL policy is learned in a simulator and is intentionally shown separately from the demand-model optimizer; it is not trained on real customer responses.

## Project layout

```text
app.py                    Streamlit dashboard
pricing_engine/data.py    Reproducible retail demo data
pricing_engine/features.py Shared feature engineering
pricing_engine/models.py  Random Forest and XGBoost demand models
pricing_engine/optimizer.py Constrained price search
pricing_engine/timeseries.py Weekly seasonal demand forecasting
pricing_engine/rl.py      Inventory-aware Q-learning simulator
tests/test_engine.py     Focused unit tests
```
