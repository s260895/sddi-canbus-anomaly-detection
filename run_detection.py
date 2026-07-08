"""Headless end-to-end run: loader -> features -> IsolationForest scoring.

Usage:  python run_detection.py [--contamination 0.005]

Prints per-trip anomaly counts for the 2021-03-01 test trips and the top
flagged moments with GPS coordinates.
"""

import argparse

from canbus.detect import anomaly_table, detect_anomalies, split_train_test
from canbus.features import FEATURE_COLUMNS, build_features
from canbus.loader import load_trips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contamination", type=float, default=0.005)
    parser.add_argument("--data-dir", default=".")
    args = parser.parse_args()

    df = load_trips(args.data_dir)
    print(f"Loaded {len(df):,} rows from {df['trip'].nunique()} trips")

    feats = build_features(df)
    print(f"Built {len(FEATURE_COLUMNS)} engineered features: {FEATURE_COLUMNS}")

    train, test = split_train_test(feats)
    print(f"Train rows: {len(train):,} ({train['trip'].nunique()} trips) | "
          f"Test rows: {len(test):,} ({test['trip'].nunique()} trips)")

    scored, _ = detect_anomalies(feats, contamination=args.contamination)
    print(f"\ncontamination={args.contamination}")
    for trip_name, g in scored.groupby("trip"):
        n = int(g["is_anomaly"].sum())
        print(f"  {trip_name}: {n} anomalies / {len(g):,} rows ({n / len(g):.3%})")

    top = anomaly_table(scored).head(10)
    print("\nTop 10 most anomalous moments:")
    print(top[["trip", "datetime", "Latitude", "Longitude",
               "speed_mean", "wheel_disagree_max", "anomaly_score"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
