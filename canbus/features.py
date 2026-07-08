"""Engineered time-series features for CAN-bus anomaly detection.

All features are computed **per trip** (grouped on the ``trip`` column) so no
rolling window or delta ever leaks across trip boundaries.

Feature glossary
----------------
- ``speed_mean``            : mean of the four wheel speeds — the vehicle speed proxy.
- ``wheel_disagree_mean``   : mean absolute pairwise difference between the four
                              wheel speeds (|FL-FR|, |FL-RL|, ... 6 pairs). Elevated
                              values suggest wheel slip, sensor faults, or spoofed frames.
- ``wheel_disagree_max``    : worst (max) pairwise wheel-speed difference — catches a
                              single deviating wheel that the mean would dilute.
- ``speed_roll_mean_5s``    : rolling mean of ``speed_mean`` over a 5-second time
                              window — the smoothed local driving regime.
- ``speed_roll_std_5s``     : rolling std of ``speed_mean`` over the same 5-second
                              window — how erratic the speed is locally.
- ``speed_delta``           : first difference of ``speed_mean`` per second
                              (acceleration proxy); large magnitudes are harsh
                              acceleration/braking or a jumping sensor.
- ``steer_speed_interaction``: |SteeringPos - neutral| x ``speed_mean`` — large
                              steering deflection is normal when parking but
                              suspicious at speed, so the product isolates
                              hard-steering-at-speed events.
"""

from __future__ import annotations

from itertools import combinations

import pandas as pd

WHEELS = ["SpeedFL", "SpeedFR", "SpeedRL", "SpeedRR"]

#: SteeringPos value when driving straight (its overwhelming mode in these logs).
STEERING_NEUTRAL = 99

#: Columns produced by :func:`build_features` that the detector consumes.
FEATURE_COLUMNS = [
    "speed_mean",
    "wheel_disagree_mean",
    "wheel_disagree_max",
    "speed_roll_mean_5s",
    "speed_roll_std_5s",
    "speed_delta",
    "steer_speed_interaction",
]


def _trip_features(trip: pd.DataFrame) -> pd.DataFrame:
    """Compute the engineered features for a single trip (rows in time order)."""
    out = trip.copy()

    # Vehicle speed proxy: average of the four wheel-speed sensors.
    out["speed_mean"] = out[WHEELS].mean(axis=1)

    # Pairwise wheel-speed disagreement (6 pairs).
    diffs = pd.concat(
        [(out[a] - out[b]).abs() for a, b in combinations(WHEELS, 2)], axis=1
    )
    out["wheel_disagree_mean"] = diffs.mean(axis=1)
    out["wheel_disagree_max"] = diffs.max(axis=1)

    # Time-based 5-second rolling statistics of the speed proxy.
    speed = out.set_index("datetime")["speed_mean"]
    roll = speed.rolling("5s", min_periods=1)
    out["speed_roll_mean_5s"] = roll.mean().to_numpy()
    out["speed_roll_std_5s"] = roll.std().fillna(0.0).to_numpy()

    # Acceleration proxy: change in speed per second between consecutive samples.
    dt = out["time_s"].diff()
    out["speed_delta"] = (out["speed_mean"].diff() / dt).fillna(0.0)
    # Guard against duplicate timestamps producing inf.
    out.loc[~out["speed_delta"].abs().lt(float("inf")), "speed_delta"] = 0.0

    # Steering deflection scaled by speed: hard steering at speed stands out.
    out["steer_speed_interaction"] = (
        (out["SteeringPos"] - STEERING_NEUTRAL).abs() * out["speed_mean"]
    )
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered feature columns to a loaded multi-trip DataFrame.

    Expects the output of :func:`canbus.loader.load_trips` (needs ``trip``,
    ``datetime`` and ``time_s`` columns). Returns a new DataFrame with the
    original channels plus :data:`FEATURE_COLUMNS`.
    """
    parts = [
        _trip_features(g.sort_values("time_s"))
        for _, g in df.groupby("trip", sort=False)
    ]
    return pd.concat(parts, ignore_index=True)
