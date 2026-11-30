"""Part 3 Task 6.3: local Flask API serving the saved traffic regression model.

From project root:
    python Part3_machine_learning/deployment_app.py --test
    python Part3_machine_learning/deployment_app.py --serve

With --serve, POST JSON to http://127.0.0.1:5000/predict .
Example request: {"date_time":"2017-09-04T10:00:00", "weather_main":"Clear",
 "temp":294.15, "rain_1h":0, "snow_1h":0, "clouds_all":10, "is_holiday":0}
"""

import argparse
import json
import logging
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
app = Flask(__name__)


def setup_logging():
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(HERE / "deployment.log", mode="a", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


@lru_cache(maxsize=1)
def load_model():
    info = json.loads((HERE / "model_info.json").read_text(encoding="utf-8"))
    model = joblib.load(HERE / "models" / "random_forest_regression.joblib")
    logger.info("Loaded saved regression model (%d input features)", len(info["feature_columns"]))
    return model, info["feature_columns"]


def build_features(data, columns):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    needed = ["date_time", "weather_main", "temp", "rain_1h", "snow_1h", "clouds_all", "is_holiday"]
    missing = [key for key in needed if key not in data]
    if missing:
        raise ValueError(f"Missing inputs: {', '.join(missing)}")
    date = pd.to_datetime(data["date_time"], errors="raise")
    if pd.isna(date):
        raise ValueError("Invalid date_time")
    weather = str(data["weather_main"])
    supported = [item.removeprefix("weather_") for item in columns if item.startswith("weather_")]
    if weather not in supported:
        raise ValueError(f"Unsupported weather_main: {weather}")
    temperature = float(data["temp"])
    rain = float(data["rain_1h"])
    snow = float(data["snow_1h"])
    clouds = float(data["clouds_all"])
    holiday = int(data["is_holiday"])
    if not all(np.isfinite(x) for x in [temperature, rain, snow, clouds]):
        raise ValueError("Numeric inputs must be finite")
    if not (150 <= temperature <= 350 and rain >= 0 and snow >= 0 and 0 <= clouds <= 100):
        raise ValueError("Weather inputs outside supported range")
    if holiday not in (0, 1):
        raise ValueError("is_holiday must be 0 or 1")

    hour = int(date.hour)
    weekday = int(date.dayofweek)
    row = dict.fromkeys(columns, 0.0)
    row.update({
        "hour": hour, "day_of_week": weekday, "is_weekend": int(weekday >= 5),
        "hour_sin": float(np.sin(2 * np.pi * hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        "day_sin": float(np.sin(2 * np.pi * weekday / 7)),
        "day_cos": float(np.cos(2 * np.pi * weekday / 7)),
        "is_holiday": holiday, "is_rainy": int(rain > 0),
        "is_low_visibility": int(weather in {"Fog", "Mist", "Haze", "Smoke"}),
        "is_severe_weather": int(weather in {"Thunderstorm", "Snow", "Squall"}),
        "temp": temperature, "rain_1h": rain, "snow_1h": snow, "clouds_all": clouds,
    })
    row[f"weather_{weather}"] = 1.0
    return pd.DataFrame([row], columns=columns)


@app.get("/health")
def health():
    return jsonify({"status": "PASS", "service": "traffic-volume-demo"})


@app.post("/predict")
def predict():
    try:
        model, columns = load_model()
        features = build_features(request.get_json(silent=True), columns)
        value = max(0.0, float(model.predict(features)[0]))
        logger.info("Prediction request processed: %.1f vehicles", value)
        return jsonify({
            "predicted_traffic_volume": round(value, 1),
            "unit": "vehicles per recorded hour",
            "model": "random_forest_regression",
            "note": "Historical corridor prediction; not live traffic or accident probability",
        })
    except (ValueError, TypeError, KeyError) as error:
        logger.warning("Rejected prediction request: %s", error)
        return jsonify({"error": str(error)}), 400
    except (OSError, FileNotFoundError) as error:
        logger.error("Model unavailable: %s", error, exc_info=True)
        return jsonify({"error": "Prediction model unavailable"}), 503


def main():
    parser = argparse.ArgumentParser(description="Local traffic regression API demo")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve", action="store_true", help="Run the local Flask server")
    mode.add_argument("--test", action="store_true", help="Run a sample API request without starting a server")
    args = parser.parse_args()
    setup_logging()
    if args.serve:
        logger.info("Starting local API on http://127.0.0.1:5000")
        app.run(host="127.0.0.1", port=5000, debug=False)
        return 0
    # Test the route through Flask's test client, so no background server is needed.
    sample = {"date_time": "2017-09-04T10:00:00", "weather_main": "Clear",
              "temp": 294.15, "rain_1h": 0, "snow_1h": 0,
              "clouds_all": 10, "is_holiday": 1}
    with app.test_client() as client:
        response = client.post("/predict", json=sample)
    output = {"status_code": response.status_code, "request": sample,
              "response": response.get_json()}
    (HERE / "deployment_test.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    if response.status_code != 200:
        logger.error("Deployment test failed: %s", response.get_json())
        return 1
    logger.info("Deployment API test PASS; returned prediction: %s", response.get_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
