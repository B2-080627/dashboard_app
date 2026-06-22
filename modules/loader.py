"""
loader.py
---------------------------------------
Enterprise Data Loader Module

Features:
✔ CSV Upload
✔ Excel Upload
✔ Multi-file Upload
✔ Encoding Detection
✔ File Metadata
✔ Data Type Detection
✔ Column Profiling
✔ Memory Usage Stats
✔ Sheet Selection for Excel
✔ Dataset Merge
✔ Dataset Concatenation

Compatible with:
Python 3.13+
Pandas 2.x
Streamlit 1.45+
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from io import BytesIO
from typing import Dict, List, Tuple


# =====================================================
# FILE READERS
# =====================================================

def read_csv_file(uploaded_file):
    """
    Read CSV with multiple encoding attempts.
    """

    encodings = [
        "utf-8",
        "utf-8-sig",
        "latin1",
        "cp1252"
    ]

    for enc in encodings:
        try:
            uploaded_file.seek(0)

            df = pd.read_csv(
                uploaded_file,
                encoding=enc,
                low_memory=False
            )

            return df

        except Exception:
            continue

    raise Exception(
        f"Unable to read CSV file: {uploaded_file.name}"
    )


def read_excel_file(uploaded_file):
    """
    Read first sheet from Excel.
    """

    uploaded_file.seek(0)

    return pd.read_excel(
        uploaded_file,
        engine="openpyxl"
    )


# =====================================================
# EXCEL SHEET UTILITIES
# =====================================================

def get_excel_sheets(uploaded_file):
    """
    Return available Excel sheet names.
    """

    uploaded_file.seek(0)

    excel_file = pd.ExcelFile(
        uploaded_file,
        engine="openpyxl"
    )

    return excel_file.sheet_names


def read_excel_sheet(
        uploaded_file,
        sheet_name
):
    """
    Read selected sheet.
    """

    uploaded_file.seek(0)

    return pd.read_excel(
        uploaded_file,
        sheet_name=sheet_name,
        engine="openpyxl"
    )


# =====================================================
# DATASET INFORMATION
# =====================================================

def get_memory_usage(df):
    """
    Memory usage in MB.
    """

    return round(
        df.memory_usage(deep=True).sum()
        / 1024
        / 1024,
        2
    )


def get_dataset_info(df):
    """
    Comprehensive dataset information.
    """

    info = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": get_memory_usage(df),
        "missing_values": int(
            df.isnull().sum().sum()
        ),
        "duplicates": int(
            df.duplicated().sum()
        ),
        "numeric_columns": len(
            df.select_dtypes(
                include="number"
            ).columns
        ),
        "categorical_columns": len(
            df.select_dtypes(
                exclude="number"
            ).columns
        )
    }

    return info


# =====================================================
# COLUMN PROFILING
# =====================================================

def generate_column_profile(df):
    """
    Generate detailed metadata
    for each column.
    """

    profiles = []

    for col in df.columns:

        profiles.append({
            "Column": col,
            "Data Type": str(df[col].dtype),
            "Missing Values": int(
                df[col].isnull().sum()
            ),
            "Unique Values": int(
                df[col].nunique(dropna=True)
            ),
            "Memory (KB)": round(
                df[col]
                .memory_usage(deep=True)
                / 1024,
                2
            )
        })

    return pd.DataFrame(profiles)


# =====================================================
# DATA TYPE DETECTION
# =====================================================

def detect_column_types(df):
    """
    Categorize columns.
    """

    numeric_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include="object"
    ).columns.tolist()

    datetime_cols = df.select_dtypes(
        include="datetime"
    ).columns.tolist()

    bool_cols = df.select_dtypes(
        include="bool"
    ).columns.tolist()

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "boolean": bool_cols
    }


# =====================================================
# FILE DETAILS
# =====================================================

def get_file_metadata(uploaded_file):
    """
    Extract metadata from uploaded file.
    """

    return {
        "filename": uploaded_file.name,
        "size_mb": round(
            uploaded_file.size / 1024 / 1024,
            2
        ),
        "type": uploaded_file.type
    }


# =====================================================
# MULTI FILE LOADING
# =====================================================

def load_multiple_files(
        uploaded_files
):
    """
    Load all uploaded files.

    Returns:
        dict(filename -> dataframe)
    """

    datasets = {}

    for file in uploaded_files:

        try:

            if file.name.endswith(".csv"):

                df = read_csv_file(file)

            elif file.name.endswith(
                (".xlsx", ".xls")
            ):

                df = read_excel_file(file)

            else:
                continue

            datasets[file.name] = df

        except Exception as e:

            st.warning(
                f"Could not load "
                f"{file.name}: {e}"
            )

    return datasets


# =====================================================
# CONCAT DATASETS
# =====================================================

def concatenate_datasets(
        datasets: Dict[str, pd.DataFrame]
):
    """
    Concatenate datasets.
    """

    if not datasets:
        return pd.DataFrame()

    return pd.concat(
        list(datasets.values()),
        ignore_index=True
    )


# =====================================================
# MERGE DATASETS
# =====================================================

def merge_datasets(
        left_df,
        right_df,
        left_key,
        right_key,
        how="inner"
):
    """
    Merge two datasets.
    """

    return pd.merge(
        left_df,
        right_df,
        left_on=left_key,
        right_on=right_key,
        how=how
    )


# =====================================================
# STREAMLIT FILE UPLOADER
# =====================================================

def upload_section():
    """
    Streamlit upload widget.
    """

    st.sidebar.header(
        "📂 Upload Files"
    )

    files = st.sidebar.file_uploader(
        "Upload CSV or Excel",
        type=[
            "csv",
            "xlsx",
            "xls"
        ],
        accept_multiple_files=True
    )

    return files


# =====================================================
# DATA PREVIEW
# =====================================================

def show_dataset_preview(
        df,
        rows=20
):
    """
    Display preview.
    """

    st.subheader(
        "📄 Dataset Preview"
    )

    st.dataframe(
        df.head(rows),
        use_container_width=True
    )


# =====================================================
# DATASET SUMMARY CARD
# =====================================================

def show_dataset_summary(
        df
):
    """
    KPI cards.
    """

    info = get_dataset_info(df)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Rows",
        f"{info['rows']:,}"
    )

    c2.metric(
        "Columns",
        info["columns"]
    )

    c3.metric(
        "Missing Values",
        info["missing_values"]
    )

    c4.metric(
        "Memory (MB)",
        info["memory_mb"]
    )


# =====================================================
# AUTO LOAD SINGLE FILE
# =====================================================

def load_file(uploaded_file):
    """
    Smart loader.
    """

    if uploaded_file.name.endswith(".csv"):

        return read_csv_file(
            uploaded_file
        )

    elif uploaded_file.name.endswith(
            (".xlsx", ".xls")
    ):

        sheets = get_excel_sheets(
            uploaded_file
        )

        if len(sheets) > 1:

            selected_sheet = st.selectbox(
                "Select Sheet",
                sheets
            )

            return read_excel_sheet(
                uploaded_file,
                selected_sheet
            )

        return read_excel_file(
            uploaded_file
        )

    else:

        raise ValueError(
            "Unsupported file format"
        )