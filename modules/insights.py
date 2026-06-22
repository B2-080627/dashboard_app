"""
insights.py
------------------------------------------------------
Enterprise AI Insights Engine

Features
--------
✔ Automated Data Insights
✔ Correlation Insights
✔ Outlier Insights
✔ Trend Detection
✔ Anomaly Detection
✔ KPI Summaries
✔ Natural Language Narratives
✔ Executive Summary Generation
✔ LLM Prompt Generation
✔ Streamlit Insights Dashboard

Compatible:
Python 3.13+
Pandas 2+
NumPy 2+
Scikit-Learn 1.7+
Streamlit 1.45+
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import IsolationForest


# ==========================================================
# DATASET OVERVIEW
# ==========================================================

def dataset_summary(df: pd.DataFrame) -> dict:

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum())
    }


# ==========================================================
# NUMERIC COLUMNS
# ==========================================================

def get_numeric_columns(df):

    return (
        df
        .select_dtypes(include=np.number)
        .columns
        .tolist()
    )


# ==========================================================
# CORRELATION INSIGHTS
# ==========================================================

def correlation_insights(
        df,
        threshold=0.70
):

    numeric_cols = get_numeric_columns(df)

    if len(numeric_cols) < 2:
        return []

    corr = (
        df[numeric_cols]
        .corr()
    )

    insights = []

    for i in range(len(corr.columns)):

        for j in range(i + 1, len(corr.columns)):

            value = corr.iloc[i, j]

            if abs(value) >= threshold:

                relation = (
                    "positive"
                    if value > 0
                    else "negative"
                )

                insights.append(
                    f"{corr.columns[i]} and "
                    f"{corr.columns[j]} show "
                    f"a strong {relation} "
                    f"correlation ({value:.2f})."
                )

    return insights


# ==========================================================
# OUTLIER INSIGHTS
# ==========================================================

def outlier_insights(df):

    insights = []

    numeric_cols = get_numeric_columns(df)

    for col in numeric_cols:

        try:

            q1 = (
                df[col]
                .quantile(0.25)
            )

            q3 = (
                df[col]
                .quantile(0.75)
            )

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            count = len(
                df[
                    (df[col] < lower)
                    |
                    (df[col] > upper)
                ]
            )

            if count > 0:

                pct = (
                    count
                    /
                    len(df)
                    * 100
                )

                insights.append(
                    f"{col} contains "
                    f"{count} outliers "
                    f"({pct:.2f}% of rows)."
                )

        except Exception:
            pass

    return insights


# ==========================================================
# ANOMALY DETECTION
# ==========================================================

def detect_anomalies(
        df,
        contamination=0.02
):

    numeric_cols = get_numeric_columns(df)

    if len(numeric_cols) < 2:
        return pd.DataFrame()

    data = (
        df[numeric_cols]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .fillna(
            df[numeric_cols]
            .median()
        )
    )

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = (
        model.fit_predict(data)
    )

    anomalies = (
        df[predictions == -1]
        .copy()
    )

    return anomalies


# ==========================================================
# TREND DETECTION
# ==========================================================

def detect_trends(df):

    insights = []

    datetime_cols = (
        df.select_dtypes(
            include="datetime"
        )
        .columns
        .tolist()
    )

    numeric_cols = get_numeric_columns(df)

    if (
        len(datetime_cols) == 0
        or
        len(numeric_cols) == 0
    ):
        return insights

    date_col = datetime_cols[0]

    for num_col in numeric_cols:

        try:

            trend = np.polyfit(
                np.arange(len(df)),
                df[num_col]
                .fillna(
                    df[num_col]
                    .median()
                ),
                1
            )[0]

            if trend > 0:

                insights.append(
                    f"{num_col} shows "
                    f"an increasing trend."
                )

            elif trend < 0:

                insights.append(
                    f"{num_col} shows "
                    f"a decreasing trend."
                )

        except Exception:
            pass

    return insights


# ==========================================================
# KPI SUMMARY
# ==========================================================

def generate_kpis(df):

    numeric_cols = get_numeric_columns(df)

    kpis = []

    for col in numeric_cols:

        kpis.append({

            "Metric":
                col,

            "Mean":
                round(
                    df[col].mean(),
                    2
                ),

            "Median":
                round(
                    df[col].median(),
                    2
                ),

            "Min":
                round(
                    df[col].min(),
                    2
                ),

            "Max":
                round(
                    df[col].max(),
                    2
                )
        })

    return pd.DataFrame(kpis)


# ==========================================================
# QUALITY INSIGHTS
# ==========================================================

def quality_insights(df):

    insights = []

    missing_pct = (
        (
            df.isna()
            .sum()
            .sum()
        )
        /
        (
            len(df)
            *
            max(
                len(df.columns),
                1
            )
        )
        * 100
    )

    if missing_pct > 0:

        insights.append(
            f"Dataset contains "
            f"{missing_pct:.2f}% "
            f"missing values."
        )

    duplicates = (
        df.duplicated()
        .sum()
    )

    if duplicates > 0:

        insights.append(
            f"{duplicates} duplicate "
            f"rows detected."
        )

    return insights


# ==========================================================
# NATURAL LANGUAGE NARRATIVE
# ==========================================================

def generate_narrative(df):

    summary = dataset_summary(df)

    narrative = f"""
Dataset contains {summary['rows']:,} rows and
{summary['columns']} columns.

There are {summary['missing_values']} missing values
and {summary['duplicates']} duplicate rows.

The dataset appears suitable for exploratory
analysis and dashboard reporting.
"""

    return narrative.strip()


# ==========================================================
# EXECUTIVE SUMMARY
# ==========================================================

def executive_summary(df):

    lines = []

    lines.append(
        "Executive Summary"
    )

    lines.append(
        "-" * 40
    )

    lines.append(
        generate_narrative(df)
    )

    for insight in correlation_insights(df)[:5]:

        lines.append(
            f"• {insight}"
        )

    for insight in detect_trends(df)[:5]:

        lines.append(
            f"• {insight}"
        )

    return "\n".join(lines)


# ==========================================================
# LLM PROMPT GENERATOR
# ==========================================================

def generate_llm_prompt(df):

    summary = dataset_summary(df)

    prompt = f"""
Analyze this dataset.

Rows: {summary['rows']}
Columns: {summary['columns']}
Missing Values: {summary['missing_values']}
Duplicates: {summary['duplicates']}

Provide:
1. Key insights
2. Risks
3. Opportunities
4. Trends
5. Executive recommendations
"""

    return prompt.strip()


# ==========================================================
# AUTOMATED INSIGHT ENGINE
# ==========================================================

def generate_all_insights(df):

    insights = []

    insights.extend(
        quality_insights(df)
    )

    insights.extend(
        correlation_insights(df)
    )

    insights.extend(
        outlier_insights(df)
    )

    insights.extend(
        detect_trends(df)
    )

    return insights


# ==========================================================
# STREAMLIT DASHBOARD
# ==========================================================

def insights_dashboard(df):

    st.subheader(
        "🤖 AI Insights Dashboard"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Insights",
        "KPIs",
        "Executive Summary",
        "LLM Prompt"
    ])

    with tab1:

        insights = (
            generate_all_insights(df)
        )

        if insights:

            for item in insights:

                st.info(item)

        else:

            st.success(
                "No major issues detected."
            )

        anomalies = (
            detect_anomalies(df)
        )

        if len(anomalies) > 0:

            st.warning(
                f"{len(anomalies)} anomalies detected."
            )

            st.dataframe(
                anomalies.head(20),
                use_container_width=True
            )

    with tab2:

        kpi_df = generate_kpis(df)

        st.dataframe(
            kpi_df,
            use_container_width=True
        )

    with tab3:

        st.text_area(
            "Executive Summary",
            executive_summary(df),
            height=300
        )

    with tab4:

        st.code(
            generate_llm_prompt(df),
            language="text"
        )