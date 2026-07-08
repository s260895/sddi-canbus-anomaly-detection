# Vehicle CAN-Bus Anomaly Detection

Unsupervised anomaly detection on real vehicle CAN-bus telemetry, built for the **Servitization and Data Driven Innovation (SDDI)** course at JADS (2021).

## The data

Ten real driving-session logs (`IDF <date> <time>.txt`, ~480k rows total) captured from a vehicle's CAN bus over five days of commutes in February–March 2021. Each record contains:

- Per-wheel speeds (`SpeedFL`, `SpeedFR`, `SpeedRL`, `SpeedRR`)
- `SteeringPos`, `Brake`, indicators (`LDI`, `RDI`), `WiperMotor`, `AmbientAirTemperature`
- GPS position (`Latitude`, `Longitude`) and timestamp

## How it works (`notebook.ipynb`)

1. **Load & clean** — parse the tab-separated logs, split features into numeric and categorical sets, drop non-informative channels (`HighBeamFlash` is constant).
2. **Temporal split** — train on the first eight trips, hold out the two most recent trips as a test set.
3. **Model** — a `StandardScaler → PCA(2) → IsolationForest` pipeline fit on the numeric channels; the decision boundary is visualized as a contour plot with train/test points overlaid.
4. **Localization** — the flagged test-set anomalies (246 points) are mapped back to their GPS coordinates and exported to `outlier_gps.csv`, so anomalous driving moments can be plotted on a map.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

> Built against pandas 1.x (uses `DataFrame.append`); on pandas ≥2.0 replace those calls with `pd.concat`.

## Fuller version: engineered features + interactive map

Beyond the notebook, the repo now ships a small `canbus` package and a Streamlit app that work on engineered time-series features instead of raw channels:

- **`canbus/loader.py`** — globs all `IDF *.txt` logs, drops the trailing empty column, tags every row with its trip filename, and reconstructs wall-clock time by anchoring the millisecond `Timestamp` counter to the trip start encoded in the filename.
- **`canbus/features.py`** — per-trip engineered features: mean and max pairwise wheel-speed disagreement (|FL−FR|, …), 5-second rolling mean/std of speed, a per-second speed delta (acceleration proxy), and a steering-deflection × speed interaction. See the module docstring for the full glossary.
- **`canbus/detect.py`** — fits a `StandardScaler → IsolationForest` pipeline on the engineered features of all trips before 2021-03-01 (same temporal split as the notebook), scores the two 2021-03-01 trips with a configurable `contamination`, and returns the flagged rows with their GPS coordinates and timestamps.
- **`run_detection.py`** — headless end-to-end run that prints per-trip anomaly counts and the top flagged moments:

  ```bash
  python run_detection.py --contamination 0.005
  ```

- **`anomaly_app.py`** — interactive explorer:

  ```bash
  streamlit run anomaly_app.py
  ```

  The sidebar selects the contamination level (0.001–0.02) and the test trip; the page shows the trip route on a folium map with anomalies as red markers (popups show speed/steering context), a Plotly speed timeline with anomalies highlighted, and summary statistics of the engineered features. Data loading and model fitting are cached with `@st.cache_data`.

## Docker

```bash
docker compose up --build -d      # app at http://localhost:8502
docker compose --profile tools run --rm detect       # headless detection run
docker compose down --rmi local -v                   # full teardown
```
