# app.py
# ==========================================================
# Enterprise AI Dashboard Platform
# ==========================================================

import streamlit as st
import pandas as pd

# ----------------------------------------------------------
# MODULES
# ----------------------------------------------------------

from modules.loader import (
    upload_section,
    load_file,
    load_multiple_files,
    concatenate_datasets,
    show_dataset_preview,
    show_dataset_summary
)

from modules.cleaning import (
    run_auto_cleaning,
    show_quality_dashboard,
    remove_duplicates,
    fill_missing_numeric,
    fill_missing_categorical,
    clean_column_names,
    clean_text_columns,
    auto_detect_dates
)

from modules.profiling import (
    show_profiling_dashboard
)

from modules.visualization import (
    visualization_hub
)

from modules.mapping import (
    mapping_hub
)

from modules.insights import (
    insights_dashboard
)

from modules.exports import (
    export_center
)

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Enterprise AI Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.main > div {
    padding-top: 1rem;
}

.block-container {
    padding-top: 1rem;
}

.metric-card {
    padding: 1rem;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# SESSION STATE
# ==========================================================

if "raw_df" not in st.session_state:
    st.session_state.raw_df = None

if "clean_df" not in st.session_state:
    st.session_state.clean_df = None

if "loaded" not in st.session_state:
    st.session_state.loaded = False

# ==========================================================
# HEADER
# ==========================================================

st.title("📊 Enterprise AI Dashboard Platform")

st.caption(
    "Upload CSV or Excel files, clean data, "
    "generate dashboards, maps, insights, and reports."
)

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Upload",
        "Data Cleaning",
        "Profiling",
        "Visualizations",
        "GIS Mapping",
        "AI Insights",
        "Export Center"
    ]
)

st.sidebar.markdown("---")

# ==========================================================
# UPLOAD PAGE
# ==========================================================

if page == "Upload":

    st.header("📂 Data Upload")

    uploaded_files = upload_section()

    if uploaded_files:

        datasets = load_multiple_files(
            uploaded_files
        )

        if len(datasets) == 0:

            st.error(
                "No valid files loaded."
            )

        else:

            st.success(
                f"{len(datasets)} file(s) loaded."
            )

            dataset_names = list(
                datasets.keys()
            )

            selected_dataset = st.selectbox(
                "Preview Dataset",
                dataset_names
            )

            selected_df = datasets[
                selected_dataset
            ]

            st.session_state.raw_df = (
                selected_df
            )

            st.session_state.clean_df = (
                selected_df.copy()
            )

            st.session_state.loaded = True

            show_dataset_summary(
                selected_df
            )

            show_dataset_preview(
                selected_df
            )

            st.info(
                "Dataset loaded into session."
            )

# ==========================================================
# REQUIRE DATASET
# ==========================================================

if (
    page != "Upload"
    and
    not st.session_state.loaded
):

    st.warning(
        "Upload a dataset first."
    )

    st.stop()

# ==========================================================
# DATA CLEANING
# ==========================================================

if page == "Data Cleaning":

    st.header("🧹 Data Cleaning")

    df = st.session_state.clean_df

    col1, col2 = st.columns(2)

    with col1:

        auto_clean = st.button(
            "Run Auto Cleaning"
        )

        if auto_clean:

            df = run_auto_cleaning(df)

            st.session_state.clean_df = df

            st.success(
                "Auto cleaning complete."
            )

    with col2:

        remove_dup = st.button(
            "Remove Duplicates"
        )

        if remove_dup:

            df = remove_duplicates(df)

            st.session_state.clean_df = df

            st.success(
                "Duplicates removed."
            )

    st.subheader(
        "Missing Value Treatment"
    )

    numeric_strategy = st.selectbox(
        "Numeric Missing Values",
        [
            "median",
            "mean",
            "zero"
        ]
    )

    categorical_strategy = st.selectbox(
        "Categorical Missing Values",
        [
            "mode",
            "unknown"
        ]
    )

    if st.button(
        "Apply Missing Value Treatment"
    ):

        df = fill_missing_numeric(
            df,
            numeric_strategy
        )

        df = fill_missing_categorical(
            df,
            categorical_strategy
        )

        st.session_state.clean_df = df

        st.success(
            "Missing values treated."
        )

    if st.button(
        "Standardize Column Names"
    ):

        df = clean_column_names(df)

        st.session_state.clean_df = df

        st.success(
            "Column names standardized."
        )

    if st.button(
        "Clean Text Fields"
    ):

        df = clean_text_columns(df)

        st.session_state.clean_df = df

        st.success(
            "Text cleaned."
        )

    if st.button(
        "Auto Detect Dates"
    ):

        df = auto_detect_dates(df)

        st.session_state.clean_df = df

        st.success(
            "Date columns detected."
        )

    show_quality_dashboard(
        st.session_state.clean_df
    )

    st.subheader("Preview")

    st.dataframe(
        st.session_state.clean_df.head(100),
        use_container_width=True
    )

# ==========================================================
# PROFILING
# ==========================================================

elif page == "Profiling":

    st.header("📈 Data Profiling")

    show_profiling_dashboard(
        st.session_state.clean_df
    )

# ==========================================================
# VISUALIZATIONS
# ==========================================================

elif page == "Visualizations":

    st.header("📊 Visualization Hub")

    visualization_hub(
        st.session_state.clean_df
    )

# ==========================================================
# GIS
# ==========================================================

elif page == "GIS Mapping":

    st.header("🗺 GIS Dashboard")

    mapping_hub(
        st.session_state.clean_df
    )

# ==========================================================
# INSIGHTS
# ==========================================================

elif page == "AI Insights":

    st.header("🤖 AI Insights")

    insights_dashboard(
        st.session_state.clean_df
    )

# ==========================================================
# EXPORTS
# ==========================================================

elif page == "Export Center":

    st.header("📦 Export Center")

    export_center(
        st.session_state.clean_df
    )

# ==========================================================
# FOOTER
# ==========================================================

st.sidebar.markdown("---")

if st.session_state.loaded:

    st.sidebar.success(
        "Dataset Loaded"
    )

    st.sidebar.write(
        f"Rows: "
        f"{len(st.session_state.clean_df):,}"
    )

    st.sidebar.write(
        f"Columns: "
        f"{len(st.session_state.clean_df.columns)}"
    )

else:

    st.sidebar.info(
        "No dataset loaded."
    )

st.sidebar.markdown("---")
st.sidebar.caption(
    "Enterprise AI Dashboard Platform"
)