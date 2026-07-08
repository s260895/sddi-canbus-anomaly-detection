"""Interactive CAN-bus anomaly explorer.

Run with:  streamlit run anomaly_app.py

Trains an IsolationForest on engineered features from the pre-2021-03-01
trips and lets you explore the flagged moments of the 2021-03-01 test trips
on a map and a speed timeline.
"""

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from canbus.detect import TEST_DATE, anomaly_table, detect_anomalies
from canbus.features import FEATURE_COLUMNS, build_features
from canbus.loader import load_trips

DATA_DIR = "."

st.set_page_config(page_title="CAN-bus anomaly explorer", layout="wide")


@st.cache_data(show_spinner="Loading trips and building features...")
def get_features() -> pd.DataFrame:
    return build_features(load_trips(DATA_DIR))


@st.cache_data(show_spinner="Fitting IsolationForest...")
def get_scored(contamination: float) -> pd.DataFrame:
    test_scored, _ = detect_anomalies(get_features(), contamination=contamination)
    return test_scored


features = get_features()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
contamination = st.sidebar.slider(
    "Contamination (expected anomaly fraction)",
    min_value=0.001,
    max_value=0.02,
    value=0.005,
    step=0.001,
    format="%.3f",
)
test_trips = sorted(
    features.loc[features["trip_start"] >= TEST_DATE, "trip"].unique()
)
trip_name = st.sidebar.selectbox("Test trip (2021-03-01)", test_trips)
st.sidebar.caption(
    "Model: StandardScaler + IsolationForest fit on engineered features "
    "from all trips before 2021-03-01."
)

scored = get_scored(contamination)
trip = scored[scored["trip"] == trip_name].sort_values("time_s")
anoms = trip[trip["is_anomaly"]]

# ---------------------------------------------------------------- header
st.title("CAN-bus anomaly explorer")
st.markdown(
    f"**Trip:** `{trip_name}` &nbsp;|&nbsp; **Samples:** {len(trip):,} "
    f"&nbsp;|&nbsp; **Flagged anomalies:** {len(anoms):,} "
    f"({len(anoms) / max(len(trip), 1):.2%})"
)

# ---------------------------------------------------------------- map
st.subheader("Route map")
route = trip[["Latitude", "Longitude"]].dropna()
m = folium.Map(
    location=[route["Latitude"].mean(), route["Longitude"].mean()],
    zoom_start=12,
    tiles="cartodbpositron",
)
folium.PolyLine(
    route.to_numpy().tolist(), color="#1f77b4", weight=3, opacity=0.7
).add_to(m)
for _, row in anoms.iterrows():
    popup = folium.Popup(
        f"<b>{row['datetime']}</b><br>"
        f"speed_mean: {row['speed_mean']:.0f}<br>"
        f"wheel_disagree_max: {row['wheel_disagree_max']:.0f}<br>"
        f"SteeringPos: {row['SteeringPos']:.0f}<br>"
        f"score: {row['anomaly_score']:.4f}",
        max_width=260,
    )
    folium.CircleMarker(
        location=[row["Latitude"], row["Longitude"]],
        radius=5,
        color="red",
        fill=True,
        fill_color="red",
        fill_opacity=0.9,
        popup=popup,
    ).add_to(m)
st_folium(m, width=None, height=480, returned_objects=[])

# ---------------------------------------------------------------- timeline
st.subheader("Speed timeline")
fig = go.Figure()
fig.add_trace(
    go.Scattergl(
        x=trip["datetime"],
        y=trip["speed_mean"],
        mode="lines",
        name="speed_mean",
        line=dict(color="#1f77b4", width=1),
    )
)
fig.add_trace(
    go.Scattergl(
        x=anoms["datetime"],
        y=anoms["speed_mean"],
        mode="markers",
        name="anomaly",
        marker=dict(color="red", size=8, symbol="x"),
        customdata=anoms[["SteeringPos", "wheel_disagree_max", "anomaly_score"]],
        hovertemplate=(
            "%{x}<br>speed_mean=%{y:.0f}<br>SteeringPos=%{customdata[0]:.0f}"
            "<br>wheel_disagree_max=%{customdata[1]:.0f}"
            "<br>score=%{customdata[2]:.4f}<extra>anomaly</extra>"
        ),
    )
)
fig.update_layout(
    height=380,
    margin=dict(l=10, r=10, t=10, b=10),
    xaxis_title="Time",
    yaxis_title="Mean wheel speed (raw CAN units)",
    legend=dict(orientation="h", y=1.05),
)
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- summary
st.subheader("Summary statistics")
col1, col2 = st.columns(2)
with col1:
    st.markdown("**Engineered features on this trip**")
    st.dataframe(trip[FEATURE_COLUMNS].describe().T, use_container_width=True)
with col2:
    st.markdown("**Flagged anomalies (most anomalous first)**")
    st.dataframe(anomaly_table(trip), use_container_width=True, height=320)
