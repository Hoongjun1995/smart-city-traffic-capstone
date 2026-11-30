"""Create traffic features from the cleaned Metro Interstate dataset.

Run from the project folder:
    python part2_python/feature_engineering.py

For extra troubleshooting messages:
    python part2_python/feature_engineering.py --debug
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# Configure handlers only when this script is run directly.
def setup_logging(log_path, debug=False):
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(log_path, mode="a", encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def min_max_scale(series, name):
    """Scale a continuous variable to 0–1 for exploratory features."""
    low = series.min()
    high = series.max()
    logger.debug("%s scaling range: minimum=%s, maximum=%s", name, low, high)
    if high == low:
        logger.warning("%s has one value; scaled values set to zero", name)
        return pd.Series(0.0, index=series.index)
    return (series - low) / (high - low)


def create_features(df):
    logger.info("Before feature engineering: %d rows, %d columns", *df.shape)
    required = [
        "date_time", "holiday", "weather_main", "traffic_volume",
        "temp", "clouds_all", "rain_1h",
    ]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
    for name in ("traffic_volume", "temp", "clouds_all", "rain_1h"):
        df[name] = pd.to_numeric(df[name], errors="raise")

    # Time features: weekday numbers are Monday=0 to Sunday=6.
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    logger.info("Created hour, weekday, weekend and cyclical time features")

    # Weather features and one-hot encoding.
    df["is_holiday"] = (df["holiday"].astype(str).str.lower() != "none").astype(int)
    df["is_rainy"] = (df["rain_1h"] > 0).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(
        ["Fog", "Mist", "Haze", "Smoke"]
    ).astype(int)
    df["is_severe_weather"] = df["weather_main"].isin(
        ["Thunderstorm", "Snow", "Squall"]
    ).astype(int)
    encoded_weather = pd.get_dummies(df["weather_main"], prefix="weather", dtype=int)
    df = pd.concat([df, encoded_weather], axis=1)
    logger.info("Created weather indicators and %d weather encoding columns", encoded_weather.shape[1])

    # Two continuous variables scaled to 0–1.
    df["temp_scaled"] = min_max_scale(df["temp"], "temp")
    df["clouds_scaled"] = min_max_scale(df["clouds_all"], "clouds_all")
    logger.info("Scaled temperature and cloud coverage")

    # Congestion categories from traffic-volume quartiles (not fixed 5500 cutoff).
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.50, 0.75]).tolist()
    logger.debug("Congestion quartiles: Q1=%.2f, Q2=%.2f, Q3=%.2f", q1, q2, q3)
    df["congestion_category"] = np.select(
        [
            df["traffic_volume"] <= q1,
            df["traffic_volume"] <= q2,
            df["traffic_volume"] <= q3,
        ],
        ["Low", "Medium", "High"],
        default="Severe",
    )
    logger.info("Created quartile-based congestion categories: Low, Medium, High, Severe")
    logger.info("After feature engineering: %d rows, %d columns", *df.shape)
    return df


def main():
    parser = argparse.ArgumentParser(description="Build traffic ML features")
    parser.add_argument("--debug", action="store_true", help="Include DEBUG logging")
    args = parser.parse_args()

    part2_folder = Path(__file__).resolve().parent
    setup_logging(part2_folder / "pipeline.log", args.debug)
    source = part2_folder / "cleaned_traffic.csv"
    target = part2_folder / "feature_engineered_traffic.csv"
    try:
        data = pd.read_csv(source, keep_default_na=False)
        logger.info("Loaded cleaned data from %s", source)
        featured = create_features(data)
        featured.to_csv(target, index=False)
        logger.info("Saved feature-engineered data to %s", target)
        logger.info("Feature engineering completed successfully")
        return 0
    except (OSError, pd.errors.ParserError, ValueError, TypeError, KeyError):
        logger.error("Feature engineering failed", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
