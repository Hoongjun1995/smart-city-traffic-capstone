"""Part 3 Task 3: feedforward neural network demand prediction and SHAP.

Run from the repository root:
    python Part3_machine_learning/deep_learning.py

SHAP explains a comparable random-forest demand model, NOT the neural
network itself. This approach is explicitly allowed in the task instructions.
"""

import logging
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Save figures even when no window is available.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from supervised_models import get_features

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "Part2_python" / "feature_engineered_traffic.csv"
if not SOURCE.exists():
    SOURCE = ROOT / "part2_python" / "feature_engineered_traffic.csv"


def configure_logging():
    HERE.mkdir(exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(HERE / "deep_learning.log", mode="w", encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Feature-engineered CSV not found: {SOURCE}")
    df = pd.read_csv(SOURCE, keep_default_na=False)
    df["date_time"] = pd.to_datetime(df["date_time"])
    df = df.sort_values("date_time", kind="stable").reset_index(drop=True)
    columns, X = get_features(df)  # Same predictors used in Part 3 Task 1.
    y = df["traffic_volume"].astype(float)
    cut = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]
    logger.info("Loaded %d rows with %d input features", len(df), len(columns))
    logger.info("Chronological split: %d train / %d test", len(X_train), len(X_test))

    # Two hidden layers create a small feedforward neural network.
    # Standardise the numerical input and output to stabilise training.
    y_scaler = StandardScaler()
    train_scaled = y_scaler.fit_transform(y_train.to_numpy().reshape(-1, 1)).ravel()
    network = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu",
                             solver="adam", max_iter=100, early_stopping=True,
                             n_iter_no_change=8, random_state=42)),
    ])
    logger.info("Training 2-hidden-layer neural network (32, 16 neurons)")
    network.fit(X_train, train_scaled)
    scaled_prediction = network.predict(X_test)
    predicted = y_scaler.inverse_transform(scaled_prediction.reshape(-1, 1)).ravel()
    mae = mean_absolute_error(y_test, predicted)
    r2 = r2_score(y_test, predicted)
    epochs = network.named_steps["mlp"].n_iter_
    logger.info("Neural network: MAE=%.2f, R2=%.4f, iterations=%d", mae, r2, epochs)

    HERE.joinpath("models").mkdir(exist_ok=True)
    joblib.dump({"model": network, "target_scaler": y_scaler, "features": columns},
                HERE / "models" / "neural_network.joblib")
    logger.info("Saved trained neural network")
    pd.DataFrame([{"algorithm": "neural_network_32_16", "MAE": round(mae, 2),
                   "R2": round(r2, 4), "iterations": epochs,
                   "train_rows": len(X_train), "test_rows": len(X_test)}]).to_csv(
                       HERE / "deep_learning_results.csv", index=False)

    # Use a comparable tree-based model for explainability, as permitted by
    # the capstone instructions. This explains the random forest's predictions
    # on the SAME traffic-volume target; it is not a neural-network explanation.
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError("SHAP is not installed. Run: python -m pip install shap") from exc

    rf_file = HERE / "models" / "random_forest_regression.joblib"
    if not rf_file.exists():
        raise FileNotFoundError(f"Run supervised_models.py first; missing {rf_file}")
    forest = joblib.load(rf_file)
    sample = X_test.sample(n=min(120, len(X_test)), random_state=42)
    logger.info("Explaining existing Random Forest traffic model using SHAP (%d test rows)", len(sample))
    explainer = shap.TreeExplainer(forest)
    shap_values = np.asarray(explainer.shap_values(sample))
    importance = pd.DataFrame({
        "feature": columns,
        "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_absolute_shap", ascending=False)
    importance.to_csv(HERE / "shap_importance.csv", index=False)
    logger.info("Saved SHAP feature importance to %s", HERE / "shap_importance.csv")

    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(9, 5.5))
    plt.barh(top["feature"], top["mean_absolute_shap"])
    plt.xlabel("Mean absolute SHAP value (vehicles)")
    plt.title("SHAP importance – Random Forest traffic-demand model")
    plt.tight_layout()
    out = HERE / "shap_importance.png"
    plt.savefig(out, dpi=140)
    plt.close()
    logger.info("Saved SHAP figure to %s", out)

    explanation = (
        "Deep learning and explainability findings\n"
        "=========================================\n"
        "Neural network: 2 hidden layers of 32 and 16 neurons.\n"
        "Prediction target: hourly traffic_volume.\n"
        "Evaluation: last 20% of records by timestamp (chronological split).\n"
        f"Neural network MAE: {mae:.2f} vehicles; R-squared: {r2:.4f}.\n"
        f"Training iterations: {epochs}.\n"
        "\nExplainability:\n"
        "SHAP was applied to the already-trained Random Forest regression model\n"
        "from Task 1, using the same inputs and traffic-volume prediction target.\n"
        "The SHAP values explain the Random Forest, NOT the neural network itself.\n"
        "We use this comparable tree model because TreeExplainer is simpler\n"
        "and faster for this assignment. High importance indicates influence\n"
        "on model predictions, not causation.\n"
        "Top three Random Forest SHAP features: " +
        ", ".join(importance["feature"].head(3)) + ".\n"
        "\nLimitations: one road corridor; weather and timing features do not\n"
        "capture all traffic factors; models can lose accuracy over time.\n"
    )
    (HERE / "deep_learning_findings.txt").write_text(explanation, encoding="utf-8")
    logger.info("Deep learning and explainability completed successfully")
    return 0


if __name__ == "__main__":
    configure_logging()
    try:
        sys.exit(main())
    except Exception:
        logger.error("Deep learning or SHAP explanation failed", exc_info=True)
        sys.exit(1)
