"""Part 3 Task 6.4-6.5: simulate error and feature drift checks.

Run from project root:
    python Part3_machine_learning/monitoring.py

Uses chronological training/testing data, saved Random Forest regression model,
and simple, documented thresholds to report PASS or ALERT.
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SOURCE = PROJECT / "Part2_python" / "feature_engineered_traffic.csv"
if not SOURCE.exists():
    SOURCE = PROJECT / "part2_python" / "feature_engineered_traffic.csv"


def setup_logging():
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(HERE / "monitoring.log", mode="a", encoding="utf-8")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)


def main():
    setup_logging()
    try:
        info = json.loads((HERE / "model_info.json").read_text(encoding="utf-8"))
        df = pd.read_csv(SOURCE, keep_default_na=False)
        df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
        df = df.sort_values("date_time", kind="stable").reset_index(drop=True)
        columns = info["feature_columns"]
        X = df[columns].apply(pd.to_numeric, errors="raise")
        y = pd.to_numeric(df["traffic_volume"], errors="raise")
        split = int(len(df) * 0.80)
        reference, current = X.iloc[:split], X.iloc[split:]
        y_current = y.iloc[split:]
        model = joblib.load(HERE / "models" / "random_forest_regression.joblib")
        predictions = model.predict(current)
        # Compare first and second halves of test period for illustration.
        half = len(current) // 2
        early_mae = float(mean_absolute_error(y_current.iloc[:half], predictions[:half]))
        later_mae = float(mean_absolute_error(y_current.iloc[half:], predictions[half:]))
        ratio = later_mae / max(early_mae, 1e-9)
        error_alert = ratio > 1.25
        rows = [{"check": "prediction_MAE_change", "reference": round(early_mae, 3),
                 "current": round(later_mae, 3), "change": round(ratio, 3),
                 "threshold": 1.25, "status": "ALERT" if error_alert else "PASS"}]
        # Standardised difference in means (train against test) for a few inputs.
        for column in ("temp", "clouds_all", "hour", "rain_1h"):
            before = float(reference[column].mean())
            after = float(current[column].mean())
            std = float(reference[column].std())
            shift = abs(after - before) / max(std, 1e-9)
            flagged = shift > 0.5
            rows.append({"check": f"feature_{column}", "reference": round(before, 3),
                         "current": round(after, 3), "change": round(shift, 3),
                         "threshold": 0.5, "status": "ALERT" if flagged else "PASS"})
        metrics = pd.DataFrame(rows)
        metrics.to_csv(HERE / "monitoring_report.csv", index=False)
        status = "ALERT" if (metrics["status"] == "ALERT").any() else "PASS"
        report = {
            "overall_status": status,
            "purpose": "Offline simulated monitoring using historical training/test periods",
            "reference_rows": int(len(reference)), "current_rows": int(len(current)),
            "error_alert_rule": "later test MAE > 1.25 * earlier test MAE",
            "feature_alert_rule": "abs(test_mean - train_mean) / train_std > 0.5",
            "checks": metrics.to_dict(orient="records"),
            "limitation": "This is not live monitoring or an automatic production retraining system",
        }
        (HERE / "monitoring_status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if status == "ALERT":
            logger.warning("Monitoring ALERT: investigation recommended; see monitoring_report.csv")
        else:
            logger.info("Monitoring PASS: drift within demonstration thresholds")
        logger.info("Saved monitoring_report.csv and monitoring_status.json")
        return 0
    except (OSError, ValueError, KeyError, TypeError, pd.errors.ParserError):
        logger.error("Monitoring simulation failed", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
