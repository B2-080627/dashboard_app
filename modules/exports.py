"""
exports.py
------------------------------------------------------
Enterprise Export & Reporting Module

Features
--------
✔ CSV Export
✔ Excel Export (multiple sheets)
✔ PDF Report Export
✔ PowerPoint Export
✔ Data Dictionary Export
✔ Profiling Report Export
✔ Dashboard Snapshot Export
✔ Streamlit Download Buttons
✔ Enterprise Reporting Utilities

Compatible:
Python 3.13+
Pandas 2+
OpenPyXL 3+
python-pptx
ReportLab
Streamlit
"""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
import streamlit as st

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak
)

from reportlab.lib.styles import (
    getSampleStyleSheet
)

from pptx import Presentation


# =====================================================
# CSV EXPORT
# =====================================================

def dataframe_to_csv(df: pd.DataFrame):

    return df.to_csv(
        index=False
    ).encode("utf-8")


# =====================================================
# EXCEL EXPORT
# =====================================================

def export_excel(
        sheets: dict
):
    """
    sheets = {
        "Data": df,
        "Profile": profile_df
    }
    """

    output = io.BytesIO()

    with pd.ExcelWriter(
            output,
            engine="openpyxl"
    ) as writer:

        for sheet_name, data in sheets.items():

            data.to_excel(
                writer,
                sheet_name=sheet_name[:31],
                index=False
            )

    output.seek(0)

    return output.getvalue()


# =====================================================
# DATA DICTIONARY
# =====================================================

def build_data_dictionary(
        df
):

    rows = []

    for col in df.columns:

        rows.append({

            "Column":
                col,

            "Data Type":
                str(
                    df[col].dtype
                ),

            "Missing Values":
                int(
                    df[col]
                    .isna()
                    .sum()
                ),

            "Unique Values":
                int(
                    df[col]
                    .nunique(
                        dropna=True
                    )
                )
        })

    return pd.DataFrame(rows)


# =====================================================
# PROFILE REPORT
# =====================================================

def build_profile_report(
        df
):

    report = pd.DataFrame({

        "Metric": [
            "Rows",
            "Columns",
            "Missing Values",
            "Duplicate Rows"
        ],

        "Value": [

            len(df),

            len(df.columns),

            int(
                df.isna()
                .sum()
                .sum()
            ),

            int(
                df.duplicated()
                .sum()
            )
        ]
    })

    return report


# =====================================================
# PDF REPORT
# =====================================================

def export_pdf_report(
        df,
        title="Data Profiling Report"
):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer
    )

    styles = (
        getSampleStyleSheet()
    )

    story = []

    story.append(
        Paragraph(
            title,
            styles["Title"]
        )
    )

    story.append(
        Spacer(1, 20)
    )

    profile = (
        build_profile_report(df)
    )

    for _, row in profile.iterrows():

        story.append(
            Paragraph(
                f"{row['Metric']}: "
                f"{row['Value']}",
                styles["BodyText"]
            )
        )

    story.append(
        Spacer(1, 20)
    )

    story.append(
        Paragraph(
            "Columns",
            styles["Heading2"]
        )
    )

    for col in df.columns:

        story.append(
            Paragraph(
                col,
                styles["BodyText"]
            )
        )

    story.append(
        PageBreak()
    )

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# POWERPOINT
# =====================================================

def export_powerpoint(
        df,
        title="Dashboard Report"
):

    prs = Presentation()

    slide = prs.slides.add_slide(
        prs.slide_layouts[0]
    )

    slide.shapes.title.text = title

    slide.placeholders[
        1
    ].text = (
        f"Generated on "
        f"{datetime.now()}"
    )

    slide = prs.slides.add_slide(
        prs.slide_layouts[1]
    )

    slide.shapes.title.text = (
        "Dataset Overview"
    )

    content = (
        f"Rows: {len(df)}\n"
        f"Columns: {len(df.columns)}\n"
        f"Missing: "
        f"{df.isna().sum().sum()}\n"
        f"Duplicates: "
        f"{df.duplicated().sum()}"
    )

    slide.placeholders[
        1
    ].text = content

    output = io.BytesIO()

    prs.save(output)

    output.seek(0)

    return output.getvalue()


# =====================================================
# SNAPSHOT EXPORT
# =====================================================

def export_html_snapshot(
        html_text
):

    return html_text.encode(
        "utf-8"
    )


# =====================================================
# STREAMLIT DOWNLOADS
# =====================================================

def csv_download_button(
        df,
        label="Download CSV"
):

    st.download_button(
        label=label,
        data=dataframe_to_csv(df),
        file_name="dataset.csv",
        mime="text/csv"
    )


def excel_download_button(
        sheets,
        label="Download Excel"
):

    st.download_button(
        label=label,
        data=export_excel(
            sheets
        ),
        file_name="report.xlsx",
        mime=(
            "application/vnd.openxmlformats-"
            "officedocument.spreadsheetml.sheet"
        )
    )


def pdf_download_button(
        df,
        label="Download PDF"
):

    st.download_button(
        label=label,
        data=export_pdf_report(df),
        file_name="report.pdf",
        mime="application/pdf"
    )


def ppt_download_button(
        df,
        label="Download PowerPoint"
):

    st.download_button(
        label=label,
        data=export_powerpoint(df),
        file_name="report.pptx",
        mime=(
            "application/vnd.openxmlformats-"
            "officedocument.presentationml.presentation"
        )
    )


# =====================================================
# ENTERPRISE REPORT PACKAGE
# =====================================================

def build_report_package(
        df
):

    dictionary = (
        build_data_dictionary(df)
    )

    profile = (
        build_profile_report(df)
    )

    excel_bytes = (
        export_excel(
            {
                "Data": df,
                "Data Dictionary":
                    dictionary,
                "Profile":
                    profile
            }
        )
    )

    return {

        "excel":
            excel_bytes,

        "pdf":
            export_pdf_report(df),

        "ppt":
            export_powerpoint(df),

        "dictionary":
            dictionary,

        "profile":
            profile
    }


# =====================================================
# EXPORT CENTER
# =====================================================

def export_center(df):

    st.subheader(
        "📦 Export Center"
    )

    package = (
        build_report_package(df)
    )

    c1, c2 = st.columns(2)

    with c1:

        csv_download_button(df)

        excel_download_button(
            {
                "Data": df,
                "Dictionary":
                    package[
                        "dictionary"
                    ],
                "Profile":
                    package[
                        "profile"
                    ]
            }
        )

    with c2:

        pdf_download_button(df)

        ppt_download_button(df)

    st.success(
        "Reports ready for download."
    )