"""Part 3 Task 5: recommend lower-traffic travel times for one I-94 corridor.

From repository root:
    python Part3_machine_learning/recommendation_system.py
    python Part3_machine_learning/recommendation_system.py --day-type weekend --weather Rain

Recommendations are historical, not live traffic forecasts.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
SOURCE = PROJECT / "Part2_python" / "cleaned_traffic.csv"
if not SOURCE.exists():
    SOURCE = PROJECT / "part2_python" / "cleaned_traffic.csv"


def setup_logging():
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for handler in (logging.StreamHandler(),
                    logging.FileHandler(HERE / "recommendation.log", mode="a", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def load_data():
    df = pd.read_csv(SOURCE)
    required = {"date_time", "traffic_volume", "weather_main"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns: {sorted(required - set(df.columns))}")
    df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
    df["hour"] = df["date_time"].dt.hour
    df["day_type"] = df["date_time"].dt.dayofweek.map(
        lambda day: "weekend" if day >= 5 else "weekday"
    )
    logger.info("Loaded %d traffic observations", len(df))
    return df


def recommend(df, day_type="weekday", weather="All"):
    if day_type not in ("weekday", "weekend"):
        raise ValueError("Day type must be weekday or weekend")
    selected = df.loc[df["day_type"] == day_type].copy()
    if weather != "All":
        selected = selected.loc[selected["weather_main"].str.casefold() == weather.casefold()]
    if selected.empty:
        raise ValueError(f"No historical data for {day_type} and weather={weather}")

    # Practical 2-hour travel windows between 06:00 and 22:00.
    rows = []
    for start_hour in range(6, 21):
        window = selected.loc[selected["hour"].isin([start_hour, start_hour + 1])]
        if len(window) < 30:
            continue
        rows.append({
            "day_type": day_type,
            "weather": weather,
            "start_hour": start_hour,
            "end_hour": start_hour + 2,
            "records": len(window),
            "avg_traffic": round(window["traffic_volume"].mean(), 1),
        })
    if not rows:
        raise ValueError("Not enough observations to recommend a travel window")
    ranking = pd.DataFrame(rows).sort_values(["avg_traffic", "start_hour"]).head(3)
    ranking = ranking.reset_index(drop=True)
    best = ranking.iloc[0]
    message = (f"For a {day_type} trip in {weather.lower()} weather, consider traveling "
               f"between {int(best.start_hour):02d}:00 and {int(best.end_hour):02d}:00. "
               f"Historical average traffic in this 2-hour window was "
               f"{best.avg_traffic:,.0f} vehicles per recorded hour "
               f"({int(best.records)} observations). "
               "This is not a live traffic or alternative-route recommendation.")
    logger.info("Selected %s, weather %s, travel window %02d-%02d",
                day_type, weather, best.start_hour, best.end_hour)
    return ranking, message


def main():
    parser = argparse.ArgumentParser(description="Historical traffic travel timing recommendations")
    parser.add_argument("--day-type", choices=["weekday", "weekend"], default="weekday")
    parser.add_argument("--weather", default="All", help="Weather condition, e.g. Clear, Clouds, Rain, or All")
    args = parser.parse_args()
    setup_logging()
    try:
        df = load_data()
        _, selected_message = recommend(df, args.day_type, args.weather)
        scenarios = [("weekday", "All"), ("weekday", "Clear"),
                     ("weekday", "Rain"), ("weekend", "All")]
        messages = []
        all_windows = []
        for day_type, weather in scenarios:
            windows, message = recommend(df, day_type, weather)
            all_windows.append(windows)
            messages.append(message)
        pd.concat(all_windows).to_csv(HERE / "recommendation_windows.csv", index=False)
        (HERE / "recommendation_examples.txt").write_text("\n\n".join(messages) + "\n", encoding="utf-8")
        logger.info("Saved recommendations and sample travel windows")
        print(selected_message)  # Direct result of the user-facing command.
        return 0
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        logger.error("Recommendation system failed", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
