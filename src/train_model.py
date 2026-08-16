import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "energy_clean.csv"
FIG_DIR = ROOT / "reports" / "figures"
METRICS_PATH = ROOT / "reports" / "metrics.json"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

TARGET = "Appliances"
WEATHER_COLS = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]
ROOM_COLS = ["T1", "RH_1", "T2", "RH_2", "T3", "RH_3", "T6", "RH_6"]
CALENDAR_COLS = ["hour", "day_of_week", "is_weekend"]
CONTROL_COLS = ["rv1", "rv2"]
LSTM_FEATURES = [TARGET] + WEATHER_COLS + ROOM_COLS
LOOKBACK = 24
HORIZON = 6
TEST_FRACTION = 0.2
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


def add_features(df):
    df = df.copy()
    for lag in [1, 2, 3, 6, 144]:
        df[f"lag_{lag}"] = df[TARGET].shift(lag)
    for window in [6, 18]:
        df[f"roll_mean_{window}"] = df[TARGET].shift(1).rolling(window).mean()
        df[f"roll_std_{window}"] = df[TARGET].shift(1).rolling(window).std()
    df["target_future"] = df[TARGET].shift(-HORIZON)
    return df.dropna().reset_index(drop=True)


def mape(y_true, y_pred):
    return float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1, None))) * 100)


def evaluate(name, y_true, y_pred, results):
    results[name] = {
        "mae": round(mean_absolute_error(y_true, y_pred), 2),
        "rmse": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
        "mape_pct": round(mape(y_true, y_pred), 2),
    }
    print(name, results[name])


def make_sequences(feature_arr, target_arr, lookback, horizon):
    X, y = [], []
    for i in range(lookback, len(feature_arr) - horizon):
        X.append(feature_arr[i - lookback:i])
        y.append(target_arr[i + horizon])
    return np.array(X), np.array(y)


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    results = {}

    feat_df = add_features(df)
    feature_cols = [c for c in feat_df.columns if c.startswith("lag_") or c.startswith("roll_")] + WEATHER_COLS + ROOM_COLS + CALENDAR_COLS + CONTROL_COLS
    split_idx = int(len(feat_df) * (1 - TEST_FRACTION))
    train_df, test_df = feat_df.iloc[:split_idx], feat_df.iloc[split_idx:]
    val_split = int(len(train_df) * 0.9)
    fit_df, val_df = train_df.iloc[:val_split], train_df.iloc[val_split:]

    naive_pred = test_df[TARGET].values
    evaluate("naive_persistence", test_df["target_future"].values, naive_pred, results)

    xgb = XGBRegressor(
        n_estimators=1000, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
        reg_lambda=5.0, reg_alpha=1.0, random_state=SEED, early_stopping_rounds=50, eval_metric="mae",
    )
    xgb.fit(fit_df[feature_cols], fit_df["target_future"], eval_set=[(val_df[feature_cols], val_df["target_future"])], verbose=False)
    print(f"XGBoost stopped at iteration {xgb.best_iteration}")
    xgb_pred = xgb.predict(test_df[feature_cols])
    evaluate("xgboost", test_df["target_future"].values, xgb_pred, results)

    importances = pd.Series(xgb.feature_importances_, index=feature_cols).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 8))
    top = importances.head(15)
    ax.barh(top.index[::-1], top.values[::-1], color="#1B6B6B")
    ax.set_xlabel("Feature importance")
    ax.set_title(f"XGBoost: top 15 features (predicting {HORIZON*10}-min-ahead demand)")
    fig.savefig(FIG_DIR / "02_xgboost_feature_importance.png")
    plt.close(fig)
    rv_rank = [i for i, name in enumerate(importances.index) if name in CONTROL_COLS]
    print(f"rv1/rv2 (known-random control variables) rank: {[r+1 for r in rv_rank]} out of {len(importances)} features")

    lstm_df = df[LSTM_FEATURES].copy()
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(lstm_df)
    split_idx_lstm = int(len(scaled) * (1 - TEST_FRACTION))
    train_scaled = scaled[:split_idx_lstm]
    test_scaled = scaled[split_idx_lstm - LOOKBACK - HORIZON:]

    X_train_full, y_train_full = make_sequences(train_scaled, train_scaled[:, 0], LOOKBACK, HORIZON)
    val_cut = int(len(X_train_full) * 0.9)
    X_train, y_train = X_train_full[:val_cut], y_train_full[:val_cut]
    X_val, y_val = X_train_full[val_cut:], y_train_full[val_cut:]
    X_test, y_test = make_sequences(test_scaled, test_scaled[:, 0], LOOKBACK, HORIZON)

    model = Sequential([
        LSTM(64, input_shape=(LOOKBACK, len(LSTM_FEATURES)), return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val), epochs=60, batch_size=64,
        callbacks=[EarlyStopping(patience=8, restore_best_weights=True)], verbose=0,
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(history.history["loss"], label="train loss", color="#1B6B6B")
    ax.plot(history.history["val_loss"], label="val loss", color="#B0402E")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (scaled)")
    ax.set_title(f"LSTM training curve ({len(history.history['loss'])} epochs, early-stopped)")
    ax.legend()
    fig.savefig(FIG_DIR / "03_lstm_training_curve.png")
    plt.close(fig)

    lstm_pred_scaled = model.predict(X_test, verbose=0).flatten()
    dummy = np.zeros((len(lstm_pred_scaled), len(LSTM_FEATURES)))
    dummy[:, 0] = lstm_pred_scaled
    lstm_pred = scaler.inverse_transform(dummy)[:, 0]
    dummy_true = np.zeros((len(y_test), len(LSTM_FEATURES)))
    dummy_true[:, 0] = y_test
    lstm_true = scaler.inverse_transform(dummy_true)[:, 0]
    evaluate("lstm", lstm_true, lstm_pred, results)

    n_show = 300
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(lstm_true[:n_show], label="Actual", color="#222222", lw=1.5)
    ax.plot(xgb_pred[-len(lstm_true):][:n_show], label="XGBoost", color="#1B6B6B", lw=1.2, alpha=0.8)
    ax.plot(lstm_pred[:n_show], label="LSTM", color="#B0402E", lw=1.2, alpha=0.8)
    ax.set_xlabel("Test time step (10-min intervals)")
    ax.set_ylabel("Appliance energy use (Wh)")
    ax.set_title(f"Actual vs. predicted, {HORIZON*10}-min-ahead forecast, first {n_show} test steps")
    ax.legend()
    fig.savefig(FIG_DIR / "04_actual_vs_predicted.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    metrics_df = pd.DataFrame(results).T
    metrics_df["mae"].plot(kind="bar", ax=axes[0], color=["#888888", "#1B6B6B", "#B0402E"])
    axes[0].set_ylabel("MAE (Wh)")
    axes[0].set_title("Mean Absolute Error (typical-case error)")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
    metrics_df["rmse"].plot(kind="bar", ax=axes[1], color=["#888888", "#1B6B6B", "#B0402E"])
    axes[1].set_ylabel("RMSE (Wh)")
    axes[1].set_title("Root Mean Squared Error (penalizes large misses)")
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
    fig.suptitle(f"Model comparison for {HORIZON*10}-min-ahead forecast (lower is better)")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_model_comparison.png")
    plt.close(fig)

    metrics_out = {
        "forecast_horizon_minutes": HORIZON * 10,
        "model_comparison": results,
        "rv_control_variable_rank": [int(r + 1) for r in rv_rank],
        "n_features_xgboost": len(feature_cols),
        "xgboost_best_iteration": int(xgb.best_iteration),
        "lstm_epochs_trained": len(history.history["loss"]),
        "lookback_steps": LOOKBACK,
        "test_fraction": TEST_FRACTION,
    }
    METRICS_PATH.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
