"""Create three simple charts from the cleaned traffic dataset.

From the main project folder, run:
    python Part2_python/visualizations.py
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save charts to files without opening extra windows.
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def setup_logging(log_path):
    """Send normal messages to the screen and to pipeline.log."""
    logger.setLevel(logging.INFO)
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


def save_chart(filename, output_dir):
    """Save the current chart and log its full file path."""
    path = output_dir / filename
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved figure: %s", path)


def main():
    folder = Path(__file__).resolve().parent
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    setup_logging(folder / "pipeline.log")

    try:
        csv_path = folder / "cleaned_traffic.csv"
        df = pd.read_csv(csv_path)
        logger.info("Loaded %d rows from %s", len(df), csv_path)
        required = {"date_time", "traffic_volume", "weather_main"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
        df["traffic_volume"] = pd.to_numeric(df["traffic_volume"], errors="raise")
        df["hour"] = df["date_time"].dt.hour
        df["day_type"] = df["date_time"].dt.dayofweek.map(
            lambda day: "Weekend" if day >= 5 else "Weekday"
        )

        # Chart 1: Average traffic by hour.
        hourly = df.groupby("hour")["traffic_volume"].mean().reindex(range(24))
        plt.figure(figsize=(9, 4))
        plt.bar(hourly.index, hourly.values)
        plt.title("Average Traffic Volume by Hour")
        plt.xlabel("Hour of day (0–23)")
        plt.ylabel("Average traffic volume (vehicles)")
        plt.xticks(range(24))
        save_chart("traffic_by_hour.png", figures)

        # Chart 2: Weekday vs weekend average traffic.
        day_type = df.groupby("day_type")["traffic_volume"].mean()
        day_type = day_type.reindex(["Weekday", "Weekend"])
        plt.figure(figsize=(6, 4))
        plt.bar(day_type.index, day_type.values)
        plt.title("Average Traffic: Weekday vs Weekend")
        plt.ylabel("Average traffic volume (vehicles)")
        save_chart("weekday_vs_weekend.png", figures)

        # Chart 3: Average traffic for each weather condition.
        weather = df.groupby("weather_main")["traffic_volume"].mean().sort_values()
        plt.figure(figsize=(9, 5))
        plt.barh(weather.index, weather.values)
        plt.title("Average Traffic Volume by Weather")
        plt.xlabel("Average traffic volume (vehicles)")
        save_chart("traffic_by_weather.png", figures)

        # Short explanations to include in the Part 2 report.
        peak_hour = int(hourly.idxmax())
        slow_hour = int(hourly.idxmin())
        highest_weather = weather.idxmax()
        lowest_weather = weather.idxmin()
        notes = (
            "Traffic Visualisation Findings\n"
            "\n"
            "1. Traffic by hour:\n"
            f"   The highest average traffic is at {peak_hour:02d}:00 "
            f"({hourly.loc[peak_hour]:.0f} vehicles). "
            f"The lowest is at {slow_hour:02d}:00 "
            f"({hourly.loc[slow_hour]:.0f} vehicles).\n"
            "\n"
            "2. Weekday versus weekend:\n"
            f"   Weekday average: {day_type['Weekday']:.0f} vehicles; "
            f"weekend average: {day_type['Weekend']:.0f} vehicles.\n"
            "\n"
            "3. Weather conditions:\n"
            f"   {highest_weather} has the highest average "
            f"({weather.max():.0f} vehicles), and {lowest_weather} "
            f"the lowest ({weather.min():.0f} vehicles). "
            "Weather differences are associations, not proof of causation.\n"
        )
        notes_path = figures / "chart_interpretations.txt"
        notes_path.write_text(notes, encoding="utf-8")
        logger.info("Saved chart interpretations: %s", notes_path)
        logger.info("Visualisations completed successfully")
        return 0
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        logger.error("Visualisation script failed", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
