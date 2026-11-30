"""Simple traffic analytics command-line app for the NUS capstone.

Run from the main project folder:
    python Part2_python/mini_app/traffic_app.py date 2017-09-04
    python Part2_python/mini_app/traffic_app.py busy
    python Part2_python/mini_app/traffic_app.py compare
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def setup_logging(log_file):
    """Write messages to the terminal and the existing pipeline log."""
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(log_file, mode="a", encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def load_traffic(csv_file):
    """Load the cleaned traffic records and prepare their timestamps."""
    df = pd.read_csv(csv_file)
    needed = {"date_time", "traffic_volume"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
    df["traffic_volume"] = pd.to_numeric(df["traffic_volume"], errors="raise")
    logger.info("Loaded %d traffic records for CLI", len(df))
    return df


def query_date(df, date_text):
    """Display the traffic summary for a particular date."""
    try:
        date_value = datetime.strptime(date_text, "%Y-%m-%d").date()
    except ValueError:
        raise ValueError("Invalid date. Use YYYY-MM-DD, for example 2017-09-04.") from None

    rows = df.loc[df["date_time"].dt.date == date_value]
    if rows.empty:
        print(f"No traffic records found for {date_text}.")
        return
    print(f"Traffic on {date_text}:")
    print(f"  Records: {len(rows)}")
    print(f"  Average traffic: {rows['traffic_volume'].mean():,.0f} vehicles")
    print(f"  Highest recorded traffic: {rows['traffic_volume'].max():,.0f} vehicles")


def query_busy(df):
    """Show the five hours with the highest average traffic."""
    hourly = df.groupby(df["date_time"].dt.hour)["traffic_volume"].mean()
    print("Five busiest hours by average traffic:")
    for hour, volume in hourly.nlargest(5).items():
        print(f"  {hour:02d}:00 - {volume:,.0f} vehicles")


def query_compare(df):
    """Compare average traffic on weekdays and weekends."""
    weekday = df["date_time"].dt.dayofweek < 5
    weekday_mean = df.loc[weekday, "traffic_volume"].mean()
    weekend_mean = df.loc[~weekday, "traffic_volume"].mean()
    print("Weekday and weekend traffic:")
    print(f"  Weekday average: {weekday_mean:,.0f} vehicles")
    print(f"  Weekend average: {weekend_mean:,.0f} vehicles")
    print(f"  Difference: {abs(weekday_mean - weekend_mean):,.0f} vehicles")


def main():
    folder = Path(__file__).resolve().parent.parent
    setup_logging(folder / "pipeline.log")

    parser = argparse.ArgumentParser(description="Simple traffic analytics application")
    subparsers = parser.add_subparsers(dest="command", required=True)
    date_parser = subparsers.add_parser("date", help="Traffic on a date (YYYY-MM-DD)")
    date_parser.add_argument("value", help="Date, such as 2017-09-04")
    subparsers.add_parser("busy", help="Find five busiest hours")
    subparsers.add_parser("compare", help="Compare weekdays with weekends")
    args = parser.parse_args()

    logger.info("CLI command invoked: %s; arguments: %s", args.command, vars(args))
    try:
        df = load_traffic(folder / "cleaned_traffic.csv")
        if args.command == "date":
            query_date(df, args.value)
        elif args.command == "busy":
            query_busy(df)
        elif args.command == "compare":
            query_compare(df)
        logger.info("CLI command completed: %s", args.command)
        return 0
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
        logger.error("CLI failed for command %s: %s", args.command, error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
