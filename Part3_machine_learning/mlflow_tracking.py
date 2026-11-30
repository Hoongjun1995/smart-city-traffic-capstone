"""Part 3 Tasks 4 and 6.1–6.2: track existing traffic models in MLflow.

Run from the repository root:
    python Part3_machine_learning/mlflow_tracking.py

This imports results from earlier tasks; it does NOT retrain the models.
Run it after supervised_models.py and deep_learning.py.
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import mlflow
import pandas as pd

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "supervised_results.csv"
DEEP_RESULTS = HERE / "deep_learning_results.csv"
INFO = HERE / "model_info.json"
MODELS = HERE / "models"
DB = HERE / "mlflow.db"
ARTIFACTS = HERE / "mlflow_artifacts"
EXPERIMENT = "Smart City Traffic Capstone"

# Version labels distinguish model candidates for the same prediction task.
VERSIONS = {
    "linear_regression": ("traffic_volume", "v1_baseline"),
    "random_forest_regression": ("traffic_volume", "v2_random_forest"),
    "neural_network_32_16": ("traffic_volume", "v3_neural_network"),
    "logistic_regression": ("proxy_accident_risk", "v1_baseline"),
    "random_forest_classification": ("proxy_accident_risk", "v2_random_forest"),
}


def setup_logging():
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(HERE / "mlflow_tracking.log", mode="w", encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def load_results():
    for path in (RESULTS, DEEP_RESULTS, INFO):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name}; complete Tasks 1 and 3 first")

    previous = pd.read_csv(RESULTS)
    neural = pd.read_csv(DEEP_RESULTS)
    neural["task"] = "regression"
    combined = pd.concat([previous, neural], ignore_index=True)
    details = json.loads(INFO.read_text(encoding="utf-8"))
    logger.info("Loaded %d previously evaluated models", len(combined))
    return combined, details


def selected_hyperparameters(model):
    # A saved neural network contains both a pipeline and a target scaler.
    if isinstance(model, dict):
        model = model["model"]
    params = model.get_params(deep=True)
    wanted = ("n_estimators", "max_depth", "min_samples_leaf", "class_weight",
              "max_iter", "hidden_layer_sizes", "activation", "solver", "early_stopping")
    chosen = {}
    for key, value in params.items():
        if key.split("__")[-1] in wanted and not key.endswith("__model"):
            chosen[key] = str(value)
    return chosen


def configure_tracking():
    # Store the experiment database inside Part 3 so it can be committed.
    uri = "sqlite:///" + DB.resolve().as_posix()
    mlflow.set_tracking_uri(uri)
    client = mlflow.tracking.MlflowClient()
    existing = client.get_experiment_by_name(EXPERIMENT)
    if existing is None:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        client.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    logger.info("MLflow experiment configured: %s", EXPERIMENT)
    logger.info("Tracking database: %s", DB)


def main():
    rows, details = load_results()
    configure_tracking()
    manifest = []

    for _, row in rows.iterrows():
        name = str(row["algorithm"])
        if name not in VERSIONS:
            raise ValueError(f"Unexpected algorithm in results: {name}")
        family, version = VERSIONS[name]
        model_file = MODELS / ("neural_network.joblib" if name.startswith("neural_network") else f"{name}.joblib")
        if not model_file.exists():
            raise FileNotFoundError(f"Trained model is missing: {model_file}")
        model = joblib.load(model_file)
        metrics = {
            key.lower(): float(row[key])
            for key in ("MAE", "R2", "accuracy", "precision", "recall", "F1", "ROC_AUC")
            if key in row and pd.notna(row[key])
        }

        with mlflow.start_run(run_name=f"{name}_{version}") as run:
            mlflow.set_tags({
                "task": str(row["task"]),
                "model_family": family,
                "model_version": version,
                "data_source": "Metro Interstate Traffic Volume",
                "split_method": "chronological_80_20",
                "proxy_label_note": "Not observed accidents" if family == "proxy_accident_risk" else "Not applicable",
            })
            mlflow.log_params({
                "algorithm": name,
                "train_rows": int(details["training_rows"]),
                "test_rows": int(details["testing_rows"]),
                "feature_count": len(details["feature_columns"]),
            })
            mlflow.log_params(selected_hyperparameters(model))
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(model_file), artifact_path="trained_model")
            logger.info("Logged %s (%s): %s", name, version, metrics)
            manifest.append({
                "task": row["task"], "algorithm": name,
                "model_family": family, "version": version,
                "run_id": run.info.run_id,
                **metrics,
            })

    manifest_file = HERE / "model_versions.csv"
    pd.DataFrame(manifest).to_csv(manifest_file, index=False)
    notes = (
        "MLflow experiment tracking\n"
        "=========================\n"
        "Technique selected: MLflow, because it helps compare experiments and\n"
        "retain their parameters, metrics, model files and version labels.\n"
        "\nImplementation: imported previously trained models from Parts 3 Tasks 1\n"
        "and 3. Each existing model has one MLflow run. Results were not\n"
        "retrained and metrics were not recalculated by this script.\n"
        "Version labels identify candidate model variants, not automatic\n"
        "MLflow Model Registry version numbers. See model_versions.csv.\n"
        "\nValue: makes comparisons auditable and allows saved files to be reviewed.\n"
        "Limitations: stored metrics depend on the earlier holdout test;\n"
        "one corridor and the constructed accident-risk proxy limit\n"
        "generalisability. Experiment tracking does not monitor live traffic.\n"
    )
    (HERE / "mlflow_findings.txt").write_text(notes, encoding="utf-8")
    logger.info("Saved %s and mlflow_findings.txt", manifest_file)
    logger.info("MLflow tracking completed successfully: %d runs", len(manifest))
    return 0


if __name__ == "__main__":
    setup_logging()
    try:
        sys.exit(main())
    except Exception:
        logger.error("MLflow tracking failed", exc_info=True)
        sys.exit(1)
