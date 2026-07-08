"""Load the tab-separated `IDF <date> <time>.txt` CAN-bus logs into one tidy DataFrame.

Each log line carries a `Timestamp` column in milliseconds since device boot,
so wall-clock time is reconstructed by anchoring the first sample of a trip to
the trip start encoded in the filename (`IDF YYYYMMDD HHMMSS.txt`).
"""

from __future__ import annotations

import glob
import os
import re
from datetime import datetime

import pandas as pd

# Filename pattern: "IDF 20210301 071339.txt"
_FILENAME_RE = re.compile(r"IDF (\d{8}) (\d{6})\.txt$")


def _parse_trip_start(filename: str) -> datetime:
    """Extract the trip start datetime from an IDF filename."""
    match = _FILENAME_RE.search(os.path.basename(filename))
    if match is None:
        raise ValueError(f"Not an IDF log filename: {filename!r}")
    return datetime.strptime(match.group(1) + match.group(2), "%Y%m%d%H%M%S")


def load_trip(path: str) -> pd.DataFrame:
    """Load a single IDF log file.

    Handles the trailing empty column, converts numeric channels, and adds:

    - ``trip``       : the source filename (trip identifier)
    - ``trip_start`` : trip start parsed from the filename
    - ``time_s``     : seconds since the first sample of the trip
    - ``datetime``   : reconstructed wall-clock time (trip_start + time_s)
    """
    df = pd.read_csv(path, sep="\t")

    # The logs end each line with a tab, producing a trailing empty column
    # (named " " or "Unnamed: ..."). Drop any such all-empty columns.
    junk = [c for c in df.columns if c.strip() == "" or c.startswith("Unnamed")]
    df = df.drop(columns=junk)

    trip_start = _parse_trip_start(path)
    df["trip"] = os.path.basename(path)
    df["trip_start"] = trip_start
    df["time_s"] = (df["Timestamp"] - df["Timestamp"].iloc[0]) / 1000.0
    df["datetime"] = trip_start + pd.to_timedelta(df["time_s"], unit="s")
    return df


def load_trips(data_dir: str = ".") -> pd.DataFrame:
    """Glob all ``IDF *.txt`` logs in *data_dir* and concatenate them.

    Returns one DataFrame sorted by trip start and time, with every row
    tagged by its source trip (see :func:`load_trip` for added columns).
    """
    paths = sorted(glob.glob(os.path.join(data_dir, "IDF *.txt")))
    if not paths:
        raise FileNotFoundError(f"No 'IDF *.txt' logs found in {data_dir!r}")
    frames = [load_trip(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["trip_start", "time_s"], ignore_index=True)
