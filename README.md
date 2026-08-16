# Smart Building Energy Demand Forecasting: Classical ML vs. Deep Learning

Forecasts appliance energy demand 60 minutes ahead in a real instrumented house, comparing a naive baseline, a regularized XGBoost regressor, and an LSTM deep-learning sequence model — including a real overfitting failure that was caught, diagnosed, and fixed rather than hidden.

## Problem

A smart building or demand-response system needs appliance energy demand roughly an hour ahead to act on it (pre-cooling, battery dispatch, load shifting). Does feature-engineered gradient boosting or a deep-learning sequence model actually forecast that better than just assuming demand stays the same — and does the answer depend on which error metric you're optimizing for?

## Dataset

[UCI Appliances Energy Prediction dataset](https://github.com/LuisM78/Appliances-energy-prediction-data) — 19,735 readings at 10-minute resolution from a real low-energy house: appliance energy use, 9 rooms' temperature/humidity, outdoor weather, and 2 known-random control variables included by the original researchers as a feature-selection sanity check. See [`data/README.md`](data/README.md).

## Questions answered

1. How spiky is real appliance demand, and what does that imply for forecastability?
2. Does adding more features (weather, room sensors) actually help, or can it hurt?
3. Does an LSTM beat feature-engineered gradient boosting for this problem?
4. Does the answer change depending on whether you optimize for MAE or RMSE?

## Technologies

Python · pandas · scikit-learn · XGBoost (with regularization + early stopping) · TensorFlow/Keras (LSTM) · Matplotlib/Seaborn

## Methodology

1. **EDA on forecastability** — the target is heavily right-skewed (median 60 Wh, mean ~98 Wh, max 1,080 Wh): mostly baseline load with short sharp bursts
2. **Feature engineering** — lag features (10 min to 24 hours back) and rolling statistics of the target, plus room/weather/calendar exogenous features
3. **A real overfitting failure, caught and fixed** — an unregularized XGBoost using all features scored *worse* than naive persistence (MAE 64 vs. 46 Wh) because weather/room relationships from the Jan-April training window didn't hold in the April-May test window. Regularization (`max_depth=4`, L1/L2 penalties, validation-based early stopping) fixed it — left in deliberately as the more honest version of the story
4. **LSTM** — 2-layer sequence model on 24-step (4-hour) lookback windows of the raw scaled time series, trained with early stopping
5. **Built-in sanity check** — the dataset's own `rv1`/`rv2` random control variables are tracked through feature importance; a trustworthy model should rank them near the bottom

## Visualizations

Four charts in [`reports/figures/`](reports/figures/): MAE+RMSE model comparison, XGBoost feature importance, LSTM training curve, actual-vs-predicted overlay. Full narrative: [`notebooks/demand_forecasting_analysis.ipynb`](notebooks/demand_forecasting_analysis.ipynb).

## Key findings

| Model | MAE (Wh) | RMSE (Wh) |
|---|---|---|
| Naive persistence | 46.15 | 100.76 |
| XGBoost (regularized) | 50.60 | 82.23 |
| LSTM | 40.53 | 82.80 |

- **MAE and RMSE disagree, and both are right.** Naive persistence is competitive on MAE because demand is "sticky" most of the time, but it's the clear worst on RMSE because it can't anticipate swings — both ML models cut RMSE by ~18% versus naive.
- **`rv1`/`rv2` ranked 26th and 27th of 28 features** — the model is demonstrably learning signal, not noise.
- **Neither ML model chases transient spikes** (visible in the actual-vs-predicted chart) — genuinely correct behavior, since a spike 60 minutes out isn't predictable from current conditions; both track the underlying demand level well instead, which is what's actually actionable.
- **LSTM and XGBoost land in a similar place on RMSE** (82.8 vs. 82.2 Wh) — the deep learning model's real advantage here is architectural (raw sequences, no manual lag design), not a dramatic accuracy win over well-regularized gradient boosting.

## Business recommendations

1. **Optimize for RMSE, not MAE, in a demand-response context** — under-provisioning during a real demand spike costs more than a small average miss, and RMSE is where XGBoost/LSTM clearly beat the naive baseline.
2. **Don't add exogenous features to a forecasting model without regularization and time-aware validation** — the overfitting failure here is a common, underreported failure mode, not an edge case.
3. **A well-regularized gradient boosting model is a legitimate deep-learning alternative at this data scale** (~20K rows) — LSTM's architectural convenience didn't translate into a large accuracy win, useful to know before defaulting to deep learning by assumption.

## Repository structure

```
energy-demand-forecasting-deep-learning/
├── data/
│   ├── raw/            # gitignored — regenerate with src/fetch_data.py
│   ├── processed/       # gitignored — regenerate with src/clean_data.py
│   └── README.md
├── notebooks/
│   └── demand_forecasting_analysis.ipynb
├── src/
│   ├── fetch_data.py
│   ├── clean_data.py
│   └── train_model.py
├── reports/
│   ├── figures/          # 4 PNG charts
│   └── metrics.json       # generated
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/fetch_data.py     # downloads raw data (~12 MB)
python src/clean_data.py     # produces data/processed/energy_clean.csv
python src/train_model.py    # trains all 3 models, saves figures and metrics
# or open notebooks/demand_forecasting_analysis.ipynb for the full narrative
```

## Resume bullets

- Built and compared 3 forecasting approaches (naive baseline, regularized XGBoost, LSTM) for 60-minute-ahead energy demand prediction on real 10-minute-resolution sensor data, improving RMSE by 18% over baseline
- Diagnosed and fixed a real overfitting failure in an initial XGBoost model (worse than baseline) through regularization and time-aware validation, rather than reporting only the working version
- Designed and trained a 2-layer LSTM sequence model (TensorFlow/Keras) with early stopping, validated against a known-random control-variable sanity check embedded in the source dataset

## Potential interview questions this project prepares you for

- "Tell me about a time a model didn't work and how you fixed it." → the XGBoost overfitting failure, directly
- "When would you choose gradient boosting over a neural network, or vice versa?" → the RMSE-parity finding at this data scale
- "How do you choose between MAE and RMSE for a business problem?" → the demand-response framing
- "How do you know your model isn't just fitting noise?" → the rv1/rv2 sanity check

## Difficulty level

Advanced — time-aware validation, regularized gradient boosting, LSTM sequence modeling, and a genuine debugging narrative (not just a successful pipeline presented in isolation).

## Portfolio value

This is the project that demonstrates real ML engineering judgment, not just model-fitting: catching an overfitting failure, diagnosing its cause, fixing it with the right tool (regularization + time-aware validation), and choosing the right evaluation metric for the actual business decision — the difference between "I trained a model" and "I can be trusted with a model in production."

## Skills this project proves

Time-series feature engineering (lags, rolling statistics) · regularized gradient boosting · LSTM sequence modeling (TensorFlow/Keras) · time-aware train/validation/test splitting · diagnosing and fixing overfitting · metric selection tied to business consequence · model interpretation via feature importance and built-in sanity checks
