"""
cleaning.py
----------------------------------------------------
Enterprise Data Cleaning Module

Features
---------
✔ Missing Value Treatment
✔ Duplicate Removal
✔ Data Type Conversion
✔ Outlier Detection (IQR & Z-Score)
✔ Column Renaming
✔ Text Cleaning
✔ Date Parsing
✔ Smart Recommendations
✔ Data Quality Score
✔ Quality Dashboard

Compatible:
Python 3.13+
Pandas 2.x
Streamlit 1.45+
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd
import streamlit as st


# =====================================================
# MISSING VALUES
# =====================================================

def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Missing value report.
    """

    if df.empty:

        return pd.DataFrame({
            "Column": [],
            "Missing Values": [],
            "Missing %": []
        })

    report = pd.DataFrame({

        "Column":
            df.columns,

        "Missing Values":
            df.isna().sum().values,

        "Missing %":
            (
                df.isna().mean() * 100
            ).round(2).values
    })

    return (
        report
        .sort_values(
            "Missing %",
            ascending=False
        )
        .reset_index(drop=True)
    )

def fill_missing_numeric(
        df: pd.DataFrame,
        strategy="median"
):
    """
    Fill missing values for numeric columns.
    """

    df = df.copy()

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    for col in numeric_cols:

        if strategy == "mean":
            value = df[col].mean()

        elif strategy == "median":
            value = df[col].median()

        elif strategy == "zero":
            value = 0

        else:
            continue

        df[col] = df[col].fillna(value)

    return df


def fill_missing_categorical(
        df: pd.DataFrame,
        strategy="mode"
):
    """
    Fill categorical nulls.
    """

    df = df.copy()

    cat_cols = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for col in cat_cols:

        if strategy == "mode":

            if not df[col].mode().empty:
                value = df[col].mode()[0]
            else:
                value = "Unknown"

        elif strategy == "unknown":
            value = "Unknown"

        else:
            continue

        df[col] = df[col].fillna(value)

    return df


def drop_missing_rows(df):
    return df.dropna()


def drop_missing_columns(
        df,
        threshold=80
):
    """
    Remove columns with high missing %.
    """

    pct = (
        df.isna().sum()
        / len(df)
        * 100
    )

    cols_to_keep = pct[pct < threshold].index

    return df[cols_to_keep]


# =====================================================
# DUPLICATES
# =====================================================

def duplicate_summary(df):

    count = int(df.duplicated().sum())

    return {
        "duplicate_rows": count,
        "duplicate_percent":
            round(
                count / max(len(df), 1) * 100,
                2
            )
    }


def remove_duplicates(df):
    return df.drop_duplicates()


# =====================================================
# DATA TYPE CONVERSION
# =====================================================

def convert_to_numeric(
        df,
        columns
):
    """
    Convert columns to numeric.
    """

    df = df.copy()

    for col in columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    return df


def convert_to_datetime(
        df,
        columns
):
    """
    Convert columns to datetime.
    """

    df = df.copy()

    for col in columns:

        df[col] = pd.to_datetime(
            df[col],
            errors="coerce"
        )

    return df


def convert_to_category(
        df,
        columns
):
    """
    Convert columns to category.
    """

    df = df.copy()

    for col in columns:
        df[col] = df[col].astype("category")

    return df


# =====================================================
# COLUMN RENAMING
# =====================================================

def clean_column_names(df):
    """
    Standardize column names.
    """

    df = df.copy()

    df.columns = [
        re.sub(
            r"_+",
            "_",
            re.sub(
                r"[^A-Za-z0-9_]",
                "_",
                c.strip().lower()
            )
        )
        for c in df.columns
    ]

    return df


def rename_column(
        df,
        old_name,
        new_name
):
    """
    Rename one column.
    """

    return df.rename(
        columns={
            old_name: new_name
        }
    )


# =====================================================
# TEXT CLEANING
# =====================================================

def clean_text_columns(df):

    df = df.copy()

    text_cols = df.select_dtypes(
        include="object"
    ).columns

    for col in text_cols:

        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(
                r"\s+",
                " ",
                regex=True
            )
        )

    return df


def lowercase_text(df):

    df = df.copy()

    text_cols = df.select_dtypes(
        include="object"
    ).columns

    for col in text_cols:
        df[col] = df[col].str.lower()

    return df


# =====================================================
# DATE PARSING
# =====================================================

def auto_detect_dates(df):

    df = df.copy()

    for col in df.columns:

        if df[col].dtype == "object":

            try:

                converted = pd.to_datetime(
                    df[col],
                    errors="coerce"
                )

                success_rate = (
                    converted.notna().mean()
                )

                if success_rate > 0.8:

                    df[col] = converted

            except Exception:
                pass

    return df


# =====================================================
# OUTLIERS - IQR
# =====================================================

def detect_outliers_iqr(
        df,
        column
):
    """
    IQR outlier detection.
    """

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask = (
        (df[column] < lower)
        |
        (df[column] > upper)
    )

    return df[mask]


def remove_outliers_iqr(
        df,
        column
):
    """
    Remove IQR outliers.
    """

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    return df[
        (df[column] >= lower)
        &
        (df[column] <= upper)
    ]


# =====================================================
# OUTLIERS - Z SCORE
# =====================================================

def detect_outliers_zscore(
        df,
        column,
        threshold=3
):
    """
    Z-score outliers.
    """

    mean = df[column].mean()
    std = df[column].std()

    z_scores = (
        df[column] - mean
    ) / std

    return df[
        np.abs(z_scores)
        > threshold
    ]


# =====================================================
# DATA QUALITY SCORE
# =====================================================

def calculate_quality_score(df):

    score = 100

    # Missing values penalty
    missing_pct = (
        df.isna().sum().sum()
        /
        (
            len(df)
            *
            max(len(df.columns), 1)
        )
        * 100
    )

    score -= min(
        missing_pct,
        40
    )

    # Duplicate penalty
    duplicate_pct = (
        df.duplicated().sum()
        /
        max(len(df), 1)
        * 100
    )

    score -= min(
        duplicate_pct,
        20
    )

    # Column names
    bad_cols = sum(
        [
            1
            for c in df.columns
            if " " in c
        ]
    )

    score -= min(
        bad_cols * 2,
        10
    )

    score = max(
        round(score, 1),
        0
    )

    return score


# =====================================================
# SMART RECOMMENDATIONS
# =====================================================

def smart_recommendations(df):

    recommendations = []

    missing_pct = (
        df.isna()
        .sum()
        .sum()
        /
        (
            len(df)
            * max(len(df.columns), 1)
        )
        * 100
    )

    if missing_pct > 10:

        recommendations.append(
            "High missing values detected. Consider imputation."
        )

    if df.duplicated().sum() > 0:

        recommendations.append(
            "Duplicate rows detected."
        )

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    for col in numeric_cols:

        try:

            outliers = len(
                detect_outliers_iqr(
                    df,
                    col
                )
            )

            if outliers > 0:

                recommendations.append(
                    f"{col}: {outliers} potential outliers."
                )

        except Exception:
            pass

    if len(recommendations) == 0:

        recommendations.append(
            "Dataset quality looks good."
        )

    return recommendations


# =====================================================
# CLEANING PIPELINE
# =====================================================

def run_auto_cleaning(df):

    cleaned = df.copy()

    cleaned = clean_column_names(
        cleaned
    )

    cleaned = clean_text_columns(
        cleaned
    )

    cleaned = auto_detect_dates(
        cleaned
    )

    cleaned = fill_missing_numeric(
        cleaned,
        "median"
    )

    cleaned = fill_missing_categorical(
        cleaned,
        "mode"
    )

    cleaned = remove_duplicates(
        cleaned
    )

    return cleaned


# =====================================================
# STREAMLIT QUALITY PANEL
# =====================================================

def show_quality_dashboard(df):

    st.subheader(
        "🧹 Data Quality Dashboard"
    )

    score = calculate_quality_score(
        df
    )

    st.metric(
        "Quality Score",
        f"{score}/100"
    )

    st.write(
        "### Recommendations"
    )

    recs = smart_recommendations(
        df
    )

    for rec in recs:
        st.info(rec)

    st.write(
        "### Missing Values"
    )

    st.dataframe(
        missing_summary(df),
        use_container_width=True
    )