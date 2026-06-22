"""
mapping.py
------------------------------------------------------
Enterprise GIS Mapping Module

Features
--------
✔ Folium Integration
✔ OpenStreetMap Layer
✔ Satellite Layer (Esri)
✔ Terrain Layer
✔ Marker Clustering
✔ Heatmaps
✔ Auto Lat/Lon Detection
✔ GeoJSON Support
✔ Choropleth Maps
✔ Drawing Tools
✔ Fullscreen Mode
✔ Layer Control
✔ Streamlit-Folium Integration
✔ GIS Dashboard Panel

Compatible:
Python 3.13+
Folium 0.20+
Streamlit-Folium 0.25+
Pandas 2+
"""

from __future__ import annotations

import json
import pandas as pd
import numpy as np
import streamlit as st

import folium

from folium.plugins import (
    MarkerCluster,
    HeatMap,
    Fullscreen,
    Draw,
    MiniMap,
    MeasureControl
)

from streamlit_folium import (
    st_folium
)

# ============================================================
# LAT/LON DETECTION
# ============================================================

LAT_CANDIDATES = [
    "lat",
    "latitude",
    "y",
    "gps_lat"
]

LON_CANDIDATES = [
    "lon",
    "lng",
    "longitude",
    "x",
    "gps_lon"
]


def detect_lat_lon(df):
    """
    Attempt automatic detection
    of latitude and longitude columns.
    """

    lat_col = None
    lon_col = None

    lower_cols = {
        c.lower(): c
        for c in df.columns
    }

    for candidate in LAT_CANDIDATES:
        if candidate in lower_cols:
            lat_col = lower_cols[candidate]
            break

    for candidate in LON_CANDIDATES:
        if candidate in lower_cols:
            lon_col = lower_cols[candidate]
            break

    return lat_col, lon_col


# ============================================================
# BASE MAP
# ============================================================

def create_base_map(
        center=(20.5937, 78.9629),
        zoom=4
):
    """
    Create Folium map.
    """

    m = folium.Map(
        location=center,
        zoom_start=zoom,
        control_scale=True,
        tiles=None
    )

    # OpenStreetMap
    folium.TileLayer(
        "OpenStreetMap",
        name="Street"
    ).add_to(m)

    # Satellite
    folium.TileLayer(
        tiles=(
            "https://server.arcgisonline.com/"
            "ArcGIS/rest/services/"
            "World_Imagery/MapServer/"
            "tile/{z}/{y}/{x}"
        ),
        attr="Esri",
        name="Satellite"
    ).add_to(m)

    # Terrain
    folium.TileLayer(
        tiles=(
            "https://{s}.tile.opentopomap.org/"
            "{z}/{x}/{y}.png"
        ),
        attr="OpenTopoMap",
        name="Terrain"
    ).add_to(m)

    Fullscreen().add_to(m)

    MiniMap().add_to(m)

    MeasureControl().add_to(m)

    Draw(
        export=True,
        filename="drawing.geojson"
    ).add_to(m)

    folium.LayerControl().add_to(m)

    return m


# ============================================================
# MARKER CLUSTER
# ============================================================

def add_marker_cluster(
        m,
        df,
        lat_col,
        lon_col,
        popup_cols=None
):

    cluster = MarkerCluster()

    for _, row in df.iterrows():

        popup_text = ""

        if popup_cols:

            popup_text = "<br>".join(
                [
                    f"<b>{col}</b>: {row[col]}"
                    for col in popup_cols
                ]
            )

        folium.Marker(
            location=[
                row[lat_col],
                row[lon_col]
            ],
            popup=popup_text
        ).add_to(cluster)

    cluster.add_to(m)

    return m


# ============================================================
# HEATMAP
# ============================================================

def add_heatmap(
        m,
        df,
        lat_col,
        lon_col
):

    heat_data = (
        df[
            [lat_col, lon_col]
        ]
        .dropna()
        .values
        .tolist()
    )

    HeatMap(
        heat_data
    ).add_to(m)

    return m


# ============================================================
# SIMPLE MARKERS
# ============================================================

def add_markers(
        m,
        df,
        lat_col,
        lon_col
):

    for _, row in df.iterrows():

        folium.CircleMarker(
            location=[
                row[lat_col],
                row[lon_col]
            ],
            radius=5,
            fill=True
        ).add_to(m)

    return m


# ============================================================
# GEOJSON SUPPORT
# ============================================================

def add_geojson(
        m,
        geojson_data,
        layer_name="GeoJSON"
):

    folium.GeoJson(
        geojson_data,
        name=layer_name
    ).add_to(m)

    return m


def load_geojson_file(
        uploaded_file
):
    """
    Load GeoJSON from uploaded file.
    """

    return json.load(uploaded_file)


# ============================================================
# CHOROPLETH
# ============================================================

def create_choropleth(
        m,
        geojson_data,
        data,
        columns,
        key_on,
        fill_color="YlGnBu"
):

    folium.Choropleth(
        geo_data=geojson_data,
        data=data,
        columns=columns,
        key_on=key_on,
        fill_color=fill_color,
        fill_opacity=0.7,
        line_opacity=0.3,
        legend_name=columns[1]
    ).add_to(m)

    return m


# ============================================================
# FIT BOUNDS
# ============================================================

def fit_bounds(
        m,
        df,
        lat_col,
        lon_col
):

    bounds = [
        [
            df[lat_col].min(),
            df[lon_col].min()
        ],
        [
            df[lat_col].max(),
            df[lon_col].max()
        ]
    ]

    m.fit_bounds(bounds)

    return m


# ============================================================
# MAP SUMMARY
# ============================================================

def map_summary(
        df,
        lat_col,
        lon_col
):

    return {

        "points":
            len(df),

        "lat_min":
            round(
                df[lat_col].min(),
                6
            ),

        "lat_max":
            round(
                df[lat_col].max(),
                6
            ),

        "lon_min":
            round(
                df[lon_col].min(),
                6
            ),

        "lon_max":
            round(
                df[lon_col].max(),
                6
            )
    }


# ============================================================
# GIS DASHBOARD
# ============================================================

def gis_dashboard(df):

    st.subheader(
        "🗺 GIS Dashboard"
    )

    lat_col, lon_col = (
        detect_lat_lon(df)
    )

    if not lat_col or not lon_col:

        st.warning(
            "Latitude/Longitude "
            "columns not detected."
        )

        return

    summary = map_summary(
        df,
        lat_col,
        lon_col
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Points",
        summary["points"]
    )

    c2.metric(
        "Latitude Range",
        f"{summary['lat_min']} "
        f"→ {summary['lat_max']}"
    )

    c3.metric(
        "Longitude Range",
        f"{summary['lon_min']} "
        f"→ {summary['lon_max']}"
    )

    center = (
        (
            df[lat_col]
            .mean()
        ),
        (
            df[lon_col]
            .mean()
        )
    )

    m = create_base_map(
        center=center,
        zoom=5
    )

    map_mode = st.selectbox(
        "Map Mode",
        [
            "Markers",
            "Marker Cluster",
            "Heatmap"
        ]
    )

    if map_mode == "Markers":

        m = add_markers(
            m,
            df,
            lat_col,
            lon_col
        )

    elif map_mode == "Marker Cluster":

        popup_cols = st.multiselect(
            "Popup Columns",
            df.columns.tolist()
        )

        m = add_marker_cluster(
            m,
            df,
            lat_col,
            lon_col,
            popup_cols
        )

    elif map_mode == "Heatmap":

        m = add_heatmap(
            m,
            df,
            lat_col,
            lon_col
        )

    m = fit_bounds(
        m,
        df,
        lat_col,
        lon_col
    )

    st_folium(
        m,
        width=None,
        height=700,
        returned_objects=[]
    )


# ============================================================
# GEOJSON VIEWER
# ============================================================

def geojson_viewer():

    st.subheader(
        "🌍 GeoJSON Viewer"
    )

    uploaded = st.file_uploader(
        "Upload GeoJSON",
        type=["geojson", "json"]
    )

    if uploaded:

        geojson_data = (
            load_geojson_file(
                uploaded
            )
        )

        m = create_base_map()

        add_geojson(
            m,
            geojson_data
        )

        st_folium(
            m,
            height=700
        )


# ============================================================
# MAIN MAP HUB
# ============================================================

def mapping_hub(df=None):

    tab1, tab2 = st.tabs(
        [
            "GIS Dashboard",
            "GeoJSON Viewer"
        ]
    )

    with tab1:

        if df is not None:

            gis_dashboard(df)

        else:

            st.info(
                "Upload data "
                "containing latitude "
                "and longitude columns."
            )

    with tab2:

        geojson_viewer()