"""Load and clean the Metro Interstate Traffic Volume dataset."""

import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume"
]


def setup_logging(log_file):
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    for handler in [logging.StreamHandler(), logging.FileHandler(log_file, mode="w", encoding="utf-8")]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def load_data(csv_file):
    try:
        df = pd.read_csv(csv_file, keep_default_na=False)
    except (OSError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Could not read CSV: {csv_file}") from error
    logger.info("Loaded CSV: %d rows, %d columns", *df.shape)
    return df


def validate_schema(df):
    missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    logger.info("Schema validated: all 9 expected columns found")


def clean_data(df):
    df = df.copy()

    for column in ["holiday", "weather_main", "weather_description"]:
        old = df[column].copy()
        df[column] = df[column].astype(str).str.strip()
        if column == "weather_main":
            df[column] = df[column].str.title()
        elif column == "weather_description":
            df[column] = df[column].str.lower()
        elif column == "holiday":
            df[column] = df[column].replace("", "None")
        changed = (old != df[column]).sum()
        if changed:
            logger.warning("Standardised %d rows in %s", changed, column)
        logger.info("Checked categorical column: %s", column)

    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    invalid_dates = df["date_time"].isna().sum()
    if invalid_dates:
        logger.warning("Dropped %d rows with invalid dates", invalid_dates)
        df = df.dropna(subset=["date_time"])
    logger.info("Date/time parsing completed")

    duplicates = df.duplicated().sum()
    if duplicates:
        logger.warning("Dropped %d duplicate rows", duplicates)
        df = df.drop_duplicates()
    logger.info("Duplicate check completed")

    for column in ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    invalid_volume = df["traffic_volume"].isna() | (df["traffic_volume"] < 0)
    if invalid_volume.any():
        logger.warning("Dropped %d rows with invalid traffic volume", invalid_volume.sum())
        df = df.loc[~invalid_volume].copy()
    logger.info("Traffic volume validation completed")

    checks = {
        "temp": (df["temp"].isna() | (df["temp"] <= 0) | (df["temp"] > 330)),
        "rain_1h": (df["rain_1h"].isna() | (df["rain_1h"] < 0) | (df["rain_1h"] > 9000)),
        "snow_1h": (df["snow_1h"].isna() | (df["snow_1h"] < 0)),
        "clouds_all": (df["clouds_all"].isna() | (df["clouds_all"] < 0) | (df["clouds_all"] > 100)),
    }
    months = df["date_time"].dt.month
    for column, invalid in checks.items():
        count = int(invalid.sum())
        if count:
            logger.warning("Imputing %d invalid/outlier values in %s using monthly median", count, column)
            for month in range(1, 13):
                rows = invalid & (months == month)
                if not rows.any():
                    continue
                median = df.loc[(months == month) & ~invalid, column].median()
                if pd.isna(median):
                    median = df.loc[~invalid, column].median()
                if pd.isna(median):
                    raise ValueError(f"No valid values to impute {column}")
                df.loc[rows, column] = median
        logger.info("Checked outliers and missing values in %s", column)

    logger.info("Cleaning finished: %d rows, %d columns", *df.shape)
    return df


def main():
    project_folder = Path(__file__).resolve().parent.parent
    part2_folder = Path(__file__).resolve().parent
    setup_logging(part2_folder / "pipeline.log")
    input_file = project_folder / "Part1_Data_Analytics" / "Metro_Interstate_Traffic_Volume.csv"
    output_file = part2_folder / "cleaned_traffic.csv"
    try:
        df = load_data(input_file)
        validate_schema(df)
        cleaned = clean_data(df)
        cleaned.to_csv(output_file, index=False)
        logger.info("Saved cleaned data to %s", output_file)
        logger.info("Pipeline completed successfully")
        return 0
    except Exception:
        logger.error("Pipeline failed", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
