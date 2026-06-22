"""
profiling.py
------------------------------------------------------
Enterprise Data Profiling Module

Features
--------
✔ Dataset Overview
✔ Column Profiling
✔ Statistical Summary
✔ Correlation Analysis
✔ Data Dictionary
✔ Cardinality Analysis
✔ Distribution Analysis
✔ Skewness & Kurtosis
✔ Feature Importance (Unsupervised)
✔ Quality Metrics
✔ Automated Profiling Dashboard
✔ Streamlit Components

Compatible:
Python 3.13+
Pandas 2.x
NumPy 2.x
Scikit-Learn 1.7+
Streamlit 1.45+
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

# ============================================================
# DATASET OVERVIEW
# ============================================================

def dataset_overview(df: pd.DataFrame) -> dict:

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "memory_mb":
            round(
                df.memory_usage(
                    deep=True
                ).sum()
                / 1024 / 1024,
                2
            ),
        "missing_values":
            int(
                df.isna().sum().sum()
            ),
        "duplicates":
            int(
                df.duplicated().sum()
            )
    }


# ============================================================
# COLUMN PROFILING
# ============================================================

def column_profile(df: pd.DataFrame):

    profiles = []

    for col in df.columns:

        profiles.append({
            "Column": col,
            "Data Type":
                str(df[col].dtype),

            "Missing Values":
                int(
                    df[col]
                    .isna()
                    .sum()
                ),

            "Missing %":
                round(
                    (
                        df[col]
                        .isna()
                        .mean()
                    ) * 100,
                    2
                ),

            "Unique Values":
                int(
                    df[col]
                    .nunique(
                        dropna=True
                    )
                ),

            "Memory KB":
                round(
                    df[col]
                    .memory_usage(
                        deep=True
                    ) / 1024,
                    2
                )
        })

    return pd.DataFrame(profiles)


# ============================================================
# DATA DICTIONARY
# ============================================================

def data_dictionary(df):

    dictionary = []

    for col in df.columns:

        dictionary.append({

            "Column":
                col,

            "Data Type":
                str(
                    df[col].dtype
                ),

            "Description":
                "",

            "Example":
                (
                    df[col]
                    .dropna()
                    .iloc[0]
                    if len(
                        df[col]
                        .dropna()
                    ) > 0
                    else ""
                )
        })

    return pd.DataFrame(dictionary)


# ============================================================
# STATISTICAL SUMMARY
# ============================================================

def statistical_summary(df):

    return (
        df
        .describe(
            include="all"
        )
        .transpose()
    )


# ============================================================
# NUMERIC PROFILE
# ============================================================

def numeric_profile(df):

    numeric_cols = (
        df
        .select_dtypes(
            include=np.number
        )
        .columns
    )

    result = []

    for col in numeric_cols:

        result.append({

            "Column": col,

            "Mean":
                round(
                    df[col].mean(),
                    4
                ),

            "Median":
                round(
                    df[col].median(),
                    4
                ),

            "Std":
                round(
                    df[col].std(),
                    4
                ),

            "Min":
                round(
                    df[col].min(),
                    4
                ),

            "Max":
                round(
                    df[col].max(),
                    4
                ),

            "Skewness":
                round(
                    df[col].skew(),
                    4
                ),

            "Kurtosis":
                round(
                    df[col].kurtosis(),
                    4
                )
        })

    return pd.DataFrame(result)


# ============================================================
# CATEGORICAL PROFILE
# ============================================================

def categorical_profile(df):

    cat_cols = (
        df
        .select_dtypes(
            exclude=np.number
        )
        .columns
    )

    result = []

    for col in cat_cols:

        mode_val = ""

        try:

            mode_val = (
                df[col]
                .mode()
                .iloc[0]
            )

        except Exception:
            pass

        result.append({

            "Column":
                col,

            "Unique Values":
                int(
                    df[col]
                    .nunique()
                ),

            "Top Value":
                mode_val,

            "Top Frequency":
                (
                    int(
                        df[col]
                        .value_counts()
                        .iloc[0]
                    )
                    if len(
                        df[col]
                        .value_counts()
                    ) > 0
                    else 0
                )
        })

    return pd.DataFrame(result)


# ============================================================
# CARDINALITY
# ============================================================

def cardinality_analysis(df):

    records = []

    for col in df.columns:

        unique_count = (
            df[col]
            .nunique(
                dropna=True
            )
        )

        ratio = (
            unique_count
            /
            max(
                len(df),
                1
            )
        )

        records.append({

            "Column":
                col,

            "Unique Count":
                unique_count,

            "Cardinality Ratio":
                round(
                    ratio,
                    4
                )
        })

    return pd.DataFrame(records)


# ============================================================
# CORRELATION
# ============================================================

def correlation_matrix(df):

    numeric_df = (
        df
        .select_dtypes(
            include=np.number
        )
    )

    if len(
        numeric_df.columns
    ) < 2:

        return pd.DataFrame()

    return (
        numeric_df
        .corr(
            numeric_only=True
        )
    )


def top_correlations(
        df,
        threshold=0.5
):

    corr = (
        correlation_matrix(df)
    )

    if corr.empty:
        return pd.DataFrame()

    rows = []

    cols = corr.columns

    for i in range(
            len(cols)
    ):

        for j in range(
                i + 1,
                len(cols)
        ):

            value = (
                corr.iloc[i, j]
            )

            if abs(value) >= threshold:

                rows.append({

                    "Feature A":
                        cols[i],

                    "Feature B":
                        cols[j],

                    "Correlation":
                        round(
                            value,
                            4
                        )
                })

    return (
        pd.DataFrame(rows)
        .sort_values(
            "Correlation",
            ascending=False
        )
        if rows
        else pd.DataFrame()
    )


# ============================================================
# DISTRIBUTION ANALYSIS
# ============================================================

def distribution_analysis(df):

    numeric_cols = (
        df
        .select_dtypes(
            include=np.number
        )
        .columns
    )

    results = []

    for col in numeric_cols:

        results.append({

            "Column":
                col,

            "Skewness":
                round(
                    df[col]
                    .skew(),
                    4
                ),

            "Kurtosis":
                round(
                    df[col]
                    .kurtosis(),
                    4
                ),

            "Variance":
                round(
                    df[col]
                    .var(),
                    4
                )
        })

    return pd.DataFrame(results)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def feature_importance_unsupervised(
        df
):
    """
    Uses synthetic target approach.
    Useful for exploratory ranking.
    """

    numeric_df = (
        df
        .select_dtypes(
            include=np.number
        )
        .copy()
    )

    if (
        numeric_df.shape[1]
        < 2
    ):
        return pd.DataFrame()

    numeric_df = (
        numeric_df
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    imputer = (
        SimpleImputer(
            strategy="median"
        )
    )

    X = pd.DataFrame(
        imputer.fit_transform(
            numeric_df
        ),
        columns=
        numeric_df.columns
    )

    synthetic_target = (
        X.sum(axis=1)
    )

    model = (
        RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    )

    model.fit(
        X,
        synthetic_target
    )

    importance = pd.DataFrame({

        "Feature":
            X.columns,

        "Importance":
            model.feature_importances_
    })

    return (
        importance
        .sort_values(
            "Importance",
            ascending=False
        )
    )


# ============================================================
# QUALITY METRICS
# ============================================================

def quality_metrics(df):

    total_cells = (
        len(df)
        *
        len(df.columns)
    )

    missing_pct = (
        (
            df.isna()
            .sum()
            .sum()
        )
        /
        max(
            total_cells,
            1
        )
        * 100
    )

    duplicate_pct = (
        (
            df.duplicated()
            .sum()
        )
        /
        max(
            len(df),
            1
        )
        * 100
    )

    return {

        "missing_pct":
            round(
                missing_pct,
                2
            ),

        "duplicate_pct":
            round(
                duplicate_pct,
                2
            )
    }


# ============================================================
# STREAMLIT DASHBOARD
# ============================================================

def show_profiling_dashboard(
        df
):

    st.subheader(
        "📊 Data Profiling"
    )

    overview = (
        dataset_overview(df)
    )

    c1, c2, c3, c4, c5 = (
        st.columns(5)
    )

    c1.metric(
        "Rows",
        overview["rows"]
    )

    c2.metric(
        "Columns",
        overview["columns"]
    )

    c3.metric(
        "Missing",
        overview["missing_values"]
    )

    c4.metric(
        "Duplicates",
        overview["duplicates"]
    )

    c5.metric(
        "Memory MB",
        overview["memory_mb"]
    )

    tab1, tab2, tab3, tab4, tab5 = (
        st.tabs([
            "Columns",
            "Statistics",
            "Correlation",
            "Cardinality",
            "Importance"
        ])
    )

    with tab1:

        st.dataframe(
            column_profile(df),
            use_container_width=True
        )

    with tab2:

        st.dataframe(
            statistical_summary(df),
            use_container_width=True
        )

    with tab3:

        corr = (
            correlation_matrix(df)
        )

        if not corr.empty:

            st.dataframe(
                corr,
                use_container_width=True
            )

            st.write(
                "Top Correlations"
            )

            st.dataframe(
                top_correlations(df),
                use_container_width=True
            )

    with tab4:

        st.dataframe(
            cardinality_analysis(df),
            use_container_width=True
        )

    with tab5:

        imp = (
            feature_importance_unsupervised(df)
        )

        if not imp.empty:

            st.dataframe(
                imp,
                use_container_width=True
            )