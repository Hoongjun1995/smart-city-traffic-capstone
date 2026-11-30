"""Part 3 Task 1: train and compare traffic regression and proxy-risk models.

Run from the main project folder:
    python Part3_machine_learning/supervised_models.py

The risk label is a teaching proxy, NOT actual accident data.
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, precision_score,
    r2_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

PART3 = Path(__file__).resolve().parent
PROJECT = PART3.parent
SOURCE = PROJECT / "Part2_python" / "feature_engineered_traffic.csv"
if not SOURCE.exists():
    SOURCE = PROJECT / "part2_python" / "feature_engineered_traffic.csv"
MODELS = PART3 / "models"
SEVERE_WEATHER = ["Thunderstorm", "Snow", "Squall"]


def configure_logging():
    PART3.mkdir(exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(PART3 / "supervised_models.log", mode="w", encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def get_features(df):
    # Only information available before traffic volume is observed.
    # Do NOT use traffic_volume, congestion_category or high_risk as inputs.
    columns = [
        "hour", "day_of_week", "is_weekend",
        "hour_sin", "hour_cos", "day_sin", "day_cos",
        "is_holiday", "is_rainy", "is_low_visibility", "is_severe_weather",
        "temp", "rain_1h", "snow_1h", "clouds_all",
    ]
    columns += sorted(c for c in df.columns if c.startswith("weather_") and c[8:9].isupper())
    columns = list(dict.fromkeys(columns))
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing input features: {missing}")
    numeric = df[columns].apply(pd.to_numeric, errors="raise")
    if numeric.isna().any().any():
        raise ValueError("Missing numerical feature values; check feature engineering")
    return columns, numeric


def build_targets(df):
    # Follow the congestion quartile categories constructed in Part 2.
    if "congestion_category" not in df.columns:
        raise ValueError("Missing congestion_category from Part 2")
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = (
        df["weather_main"].isin(SEVERE_WEATHER)
        | (df["is_low_visibility"] == 1)
    )
    high_risk = (high_congestion & risky_weather).astype(int)
    logger.info("Proxy high-risk class: %d of %d rows (%.1f%%)",
                high_risk.sum(), len(high_risk), 100 * high_risk.mean())
    return df["traffic_volume"].astype(float), high_risk


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    logger.info("Loading %s", SOURCE)
    df = pd.read_csv(SOURCE, keep_default_na=False)
    df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
    df = df.sort_values("date_time", kind="stable").reset_index(drop=True)
    logger.info("Loaded %d rows and %d columns", *df.shape)

    feature_columns, X = get_features(df)
    y_volume, y_risk = build_targets(df)
    split = int(len(df) * 0.80)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    volume_train, volume_test = y_volume.iloc[:split], y_volume.iloc[split:]
    risk_train, risk_test = y_risk.iloc[:split], y_risk.iloc[split:]
    logger.info("Chronological 80/20 split: %d training, %d testing rows", len(X_train), len(X_test))
    logger.info("Test interval: %s to %s", df.date_time.iloc[split], df.date_time.iloc[-1])

    regression = {
        "linear_regression": Pipeline([
            ("scaler", StandardScaler()), ("model", LinearRegression())
        ]),
        "random_forest_regression": RandomForestRegressor(
            n_estimators=60, max_depth=12, min_samples_leaf=5,
            random_state=42, n_jobs=-1,
        ),
    }
    classification = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
        ]),
        "random_forest_classification": RandomForestClassifier(
            n_estimators=60, max_depth=12, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
    }

    results = []
    for name, model in regression.items():
        logger.info("Training %s", name)
        model.fit(X_train, volume_train)
        predicted = model.predict(X_test)
        mae = mean_absolute_error(volume_test, predicted)
        r2 = r2_score(volume_test, predicted)
        logger.info("%s: MAE=%.2f, R2=%.4f", name, mae, r2)
        results.append({"task": "regression", "algorithm": name,
                        "MAE": round(mae, 2), "R2": round(r2, 4)})
        joblib.dump(model, MODELS / f"{name}.joblib")
        logger.info("Saved model: %s", MODELS / f"{name}.joblib")

    for name, model in classification.items():
        logger.info("Training %s", name)
        model.fit(X_train, risk_train)
        predicted = model.predict(X_test)
        scores = model.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": accuracy_score(risk_test, predicted),
            "precision": precision_score(risk_test, predicted, zero_division=0),
            "recall": recall_score(risk_test, predicted, zero_division=0),
            "F1": f1_score(risk_test, predicted, zero_division=0),
            "ROC_AUC": roc_auc_score(risk_test, scores),
        }
        logger.info("%s: %s", name,
                    ", ".join(f"{key}={value:.4f}" for key, value in metrics.items()))
        results.append({"task": "classification", "algorithm": name,
                        **{key: round(value, 4) for key, value in metrics.items()}})
        joblib.dump(model, MODELS / f"{name}.joblib")
        logger.info("Saved model: %s", MODELS / f"{name}.joblib")

    pd.DataFrame(results).to_csv(PART3 / "supervised_results.csv", index=False)
    (PART3 / "model_info.json").write_text(json.dumps({
        "feature_columns": feature_columns,
        "training_rows": int(split),
        "testing_rows": int(len(df) - split),
        "test_start": str(df.date_time.iloc[split]),
        "test_end": str(df.date_time.iloc[-1]),
        "severe_weather": SEVERE_WEATHER,
        "classification_target": (
            "high_risk = (congestion_category in High/Severe) AND "
            "(weather_main in severe_weather OR is_low_visibility == 1). "
            "This is a teaching proxy, NOT an observed accident label."
        ),
        "leakage_note": "traffic_volume and congestion_category excluded from predictors",
    }, indent=2), encoding="utf-8")
    logger.info("Saved evaluation results and model information")
    logger.info("Supervised learning completed successfully")
    return 0


if __name__ == "__main__":
    configure_logging()
    try:
        sys.exit(main())
    except Exception:
        logger.error("Supervised learning failed", exc_info=True)
        sys.exit(1)
