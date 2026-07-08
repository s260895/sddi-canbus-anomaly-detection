"""IsolationForest anomaly detection on the engineered CAN-bus features.

Temporal protocol (matches the notebook's split): every trip that started
before 2021-03-01 is training data; the two 2021-03-01 trips are the test set.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from canbus.features import FEATURE_COLUMNS

#: Trips starting on/after this date are held out as the test set.
TEST_DATE = pd.Timestamp("2021-03-01")


def split_train_test(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a feature DataFrame into (train, test) on :data:`TEST_DATE`."""
    is_test = features["trip_start"] >= TEST_DATE
    return features[~is_test], features[is_test]


def detect_anomalies(
    features: pd.DataFrame,
    contamination: float = 0.005,
    random_state: int = 42,
) -> tuple[pd.DataFrame, Pipeline]:
    """Fit on pre-2021-03-01 trips, score the 2021-03-01 trips.

    Parameters
    ----------
    features:
        Output of :func:`canbus.features.build_features`.
    contamination:
        Expected anomaly fraction passed to ``IsolationForest`` — also the
        fraction of *training* points used to place the score threshold.
    random_state:
        Seed for reproducible forests.

    Returns
    -------
    (test_scored, model):
        ``test_scored`` is the test rows with two added columns —
        ``anomaly_score`` (lower = more anomalous) and ``is_anomaly`` (bool) —
        including GPS coordinates (``Latitude``/``Longitude``), ``datetime``
        and the raw channels for inspection. ``model`` is the fitted
        ``StandardScaler -> IsolationForest`` pipeline.
    """
    train, test = split_train_test(features)
    if train.empty or test.empty:
        raise ValueError(
            "Temporal split produced an empty train or test set; "
            f"check trip_start values around {TEST_DATE.date()}."
        )

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train[FEATURE_COLUMNS])

    test_scored = test.copy()
    test_scored["anomaly_score"] = model.decision_function(test[FEATURE_COLUMNS])
    test_scored["is_anomaly"] = model.predict(test[FEATURE_COLUMNS]) == -1
    return test_scored, model


def anomaly_table(test_scored: pd.DataFrame) -> pd.DataFrame:
    """Return just the flagged anomalies with GPS coords, timestamps and context."""
    cols = [
        "trip",
        "datetime",
        "time_s",
        "Latitude",
        "Longitude",
        "speed_mean",
        "SteeringPos",
        "Brake",
        "anomaly_score",
    ]
    cols += [c for c in FEATURE_COLUMNS if c not in cols]
    return (
        test_scored.loc[test_scored["is_anomaly"], cols]
        .sort_values("anomaly_score")
        .reset_index(drop=True)
    )
