"""Part 3 Task 2: K-means clustering and traffic association rules.

From the main repository folder, run:
    python Part3_machine_learning/unsupervised_learning.py

Uses the prepared data from Part 2. No extra libraries beyond pandas,
NumPy and scikit-learn are needed.
"""

import itertools
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)
PART3 = Path(__file__).resolve().parent
PROJECT = PART3.parent
SOURCE = PROJECT / "Part2_python" / "feature_engineered_traffic.csv"
if not SOURCE.exists():
    SOURCE = PROJECT / "part2_python" / "feature_engineered_traffic.csv"


def setup_logging():
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(PART3 / "unsupervised.log", mode="w", encoding="utf-8"),
    ):
        handler.setFormatter(fmt)
        logger.addHandler(handler)


def load_data():
    df = pd.read_csv(SOURCE, keep_default_na=False)
    needed = ["date_time", "hour", "hour_sin", "hour_cos", "traffic_volume",
              "weather_main", "temp", "is_low_visibility", "is_severe_weather",
              "is_rainy", "is_weekend", "congestion_category"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError(f"Required columns not found: {missing}")
    if df.empty:
        raise ValueError("Input dataset is empty")
    df["date_time"] = pd.to_datetime(df["date_time"], errors="raise")
    logger.info("Loaded %d rows, %d columns from %s", *df.shape, SOURCE)
    return df


def cluster_traffic(df):
    """Cluster observed conditions; traffic volume is intentionally included."""
    weather_severity = np.select(
        [df["is_severe_weather"].eq(1),
         df["is_low_visibility"].eq(1) | df["is_rainy"].eq(1)],
        [2, 1], default=0,
    )
    features = pd.DataFrame({
        "hour_sin": df["hour_sin"],
        "hour_cos": df["hour_cos"],
        "traffic_volume": df["traffic_volume"],
        "temperature_K": df["temp"],
        "weather_severity": weather_severity,
    }).astype(float)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Clustering inputs contain invalid numerical values")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = KMeans(n_clusters=4, n_init=10, random_state=42)
    output = df.copy()
    output["cluster"] = model.fit_predict(scaled)
    logger.info("Completed K-means clustering with 4 clusters")

    summary = output.groupby("cluster").agg(
        records=("traffic_volume", "size"),
        avg_traffic=("traffic_volume", "mean"),
        avg_hour=("hour", "mean"),
        avg_temperature_K=("temp", "mean"),
        high_or_severe_pct=("congestion_category", lambda s: 100 * s.isin(["High", "Severe"]).mean()),
        main_weather=("weather_main", lambda s: s.mode().iat[0]),
    ).reset_index().sort_values("cluster")
    for name in ["avg_traffic", "avg_hour", "avg_temperature_K", "high_or_severe_pct"]:
        summary[name] = summary[name].round(2)
    summary.to_csv(PART3 / "cluster_summary.csv", index=False)
    (PART3 / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "input_columns": features.columns.tolist()},
                PART3 / "models" / "kmeans_clusters.joblib")
    logger.info("Saved cluster summary and K-means model")
    return output, summary


def assign_groups(df):
    """Make categorical transaction items for simple association-rule mining."""
    rows = df.copy()
    rows["Time"] = pd.cut(
        rows["hour"], bins=[-1, 5, 11, 17, 23],
        labels=["Night", "Morning", "Afternoon", "Evening"],
    ).astype(str)
    rows["Day"] = np.where(rows["is_weekend"].eq(1), "Weekend", "Weekday")
    weather = rows["weather_main"]
    rows["Weather"] = np.select(
        [weather.eq("Clear"), weather.eq("Clouds"),
         weather.isin(["Rain", "Drizzle", "Snow", "Thunderstorm"]),
         weather.isin(["Fog", "Mist", "Haze", "Smoke"])],
        ["Clear", "Clouds", "Precipitation", "LowVisibility"],
        default="Other",
    )
    rows["Congestion"] = rows["congestion_category"].astype(str)
    return rows


def mine_rules(df, min_support=0.02):
    """Enumerate 1- and 2-item antecedents and compute support/confidence/lift.

    Each antecedent contains at most one item per feature type, which makes
    the results straightforward to interpret.
    """
    rows = assign_groups(df)
    n = len(rows)
    source_columns = ["Time", "Day", "Weather"]
    candidates = []
    for size in (1, 2):
        for group_cols in itertools.combinations(source_columns, size):
            for values in itertools.product(*(rows[c].unique() for c in group_cols)):
                mask = np.ones(n, dtype=bool)
                for col, value in zip(group_cols, values):
                    mask &= rows[col].to_numpy() == value
                antecedent_count = int(mask.sum())
                if antecedent_count / n < min_support:
                    continue
                for level in ("Low", "Medium", "High", "Severe"):
                    outcome = rows["Congestion"].to_numpy() == level
                    both_count = int((mask & outcome).sum())
                    support = both_count / n
                    if support < min_support:
                        continue
                    base_rate = float(outcome.mean())
                    confidence = both_count / antecedent_count
                    lift = confidence / base_rate if base_rate else np.nan
                    antecedent = " AND ".join(f"{col}={val}" for col, val in zip(group_cols, values))
                    candidates.append({
                        "rule": f"{antecedent} => Congestion={level}",
                        "support": round(support, 4),
                        "confidence": round(confidence, 4),
                        "lift": round(lift, 4),
                        "matching_records": both_count,
                    })
    results = pd.DataFrame(candidates)
    if results.empty:
        raise ValueError("No association rules passed minimum support")
    results = results.sort_values(["lift", "support"], ascending=False).reset_index(drop=True)
    results.to_csv(PART3 / "association_rules.csv", index=False)
    logger.info("Saved %d association rules (minimum support %.0f%%)", len(results), min_support * 100)
    return results


def save_interpretations(summary, rules):
    lines = [
        "Part 3 Task 2 - Unsupervised Learning Findings",
        "",
        "K-means (4 clusters): traffic volume, time, temperature and weather severity",
        "were used for grouping. Cluster numbers are arbitrary, not rankings.",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"Cluster {int(row.cluster)}: {int(row.records):,} records; average traffic "
            f"{row.avg_traffic:,.0f}; average hour {row.avg_hour:.1f}; "
            f"most common weather {row.main_weather}; "
            f"{row.high_or_severe_pct:.1f}% High/Severe congestion."
        )
    lines.extend(["", "Association rules with the highest lift:"])
    for _, row in rules.head(5).iterrows():
        lines.append(f"{row['rule']}: lift={row.lift:.2f}, confidence={row.confidence:.2f}, "
                     f"support={row.support:.2f}")
    lines.extend(["", "Lift above 1 indicates the congestion level is more common with those",
                  "conditions than in the dataset overall. These are associations, not causes."])
    dest = PART3 / "unsupervised_findings.txt"
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved interpretations to %s", dest)


def main():
    try:
        data = load_data()
        _, clusters = cluster_traffic(data)
        rules = mine_rules(data)
        save_interpretations(clusters, rules)
        logger.info("Unsupervised learning completed successfully")
        return 0
    except Exception:
        logger.error("Unsupervised learning failed", exc_info=True)
        return 1


if __name__ == "__main__":
    setup_logging()
    sys.exit(main())
