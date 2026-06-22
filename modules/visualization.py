"""
visualization.py
Enterprise Visualization Module
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ==========================================================
# SAFE CHART RENDERER
# ==========================================================

def show_chart(fig, key):
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key
    )


# ==========================================================
# HELPERS
# ==========================================================

def get_numeric_columns(df):
    return df.select_dtypes(include=np.number).columns.tolist()


def get_categorical_columns(df):
    return df.select_dtypes(exclude=np.number).columns.tolist()


# ==========================================================
# CHARTS
# ==========================================================

def histogram(df, column, bins=30):
    return px.histogram(
        df,
        x=column,
        nbins=bins,
        title=f"Distribution of {column}"
    )


def scatter_plot(df, x, y):
    return px.scatter(
        df,
        x=x,
        y=y,
        title=f"{x} vs {y}"
    )


def line_chart(df, x, y):
    return px.line(
        df,
        x=x,
        y=y,
        title=f"{y} over {x}"
    )


def bar_chart(df, x, y):
    return px.bar(
        df,
        x=x,
        y=y,
        title=f"{y} by {x}"
    )


def box_plot(df, y):
    return px.box(
        df,
        y=y,
        title=f"Box Plot - {y}"
    )


def violin_plot(df, y):
    return px.violin(
        df,
        y=y,
        box=True,
        points="all",
        title=f"Violin Plot - {y}"
    )


def pie_chart(df, names, values):
    return px.pie(
        df,
        names=names,
        values=values,
        title=f"{values} by {names}"
    )


# ==========================================================
# HEATMAP
# ==========================================================

def correlation_heatmap(df):

    numeric_df = df.select_dtypes(include=np.number)

    if len(numeric_df.columns) < 2:
        return None

    corr = numeric_df.corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            text=np.round(corr.values, 2),
            texttemplate="%{text}"
        )
    )

    fig.update_layout(
        title="Correlation Heatmap",
        height=650
    )

    return fig


# ==========================================================
# SCATTER MATRIX
# ==========================================================

def pairwise_scatter_matrix(df):

    numeric_cols = get_numeric_columns(df)

    if len(numeric_cols) < 2:
        return None

    return px.scatter_matrix(
        df,
        dimensions=numeric_cols[:8]
    )


# ==========================================================
# KPI SECTION
# ==========================================================

def show_kpis(df):

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing", int(df.isna().sum().sum()))
    c4.metric("Duplicates", int(df.duplicated().sum()))


# ==========================================================
# DASHBOARD
# ==========================================================

def dashboard_widgets(df):

    st.subheader("📊 Dashboard")

    show_kpis(df)

    numeric_cols = get_numeric_columns(df)

    if len(numeric_cols) > 0:

        fig = histogram(
            df,
            numeric_cols[0]
        )

        show_chart(
            fig,
            "dashboard_histogram"
        )

    heatmap = correlation_heatmap(df)

    if heatmap is not None:

        show_chart(
            heatmap,
            "dashboard_heatmap"
        )


# ==========================================================
# INTERACTIVE BUILDER
# ==========================================================

def interactive_chart_builder(df):

    st.subheader(
        "📈 Interactive Chart Builder"
    )

    cols = df.columns.tolist()

    chart_type = st.selectbox(
        "Chart Type",
        [
            "Histogram",
            "Scatter",
            "Line",
            "Bar",
            "Box",
            "Violin",
            "Pie"
        ]
    )

    if chart_type == "Histogram":

        col = st.selectbox(
            "Column",
            cols
        )

        fig = histogram(df, col)

        show_chart(
            fig,
            "histogram_builder"
        )

    elif chart_type == "Scatter":

        x = st.selectbox(
            "X Axis",
            cols
        )

        y = st.selectbox(
            "Y Axis",
            cols,
            index=min(
                1,
                len(cols)-1
            )
        )

        fig = scatter_plot(
            df,
            x,
            y
        )

        show_chart(
            fig,
            "scatter_builder"
        )

    elif chart_type == "Line":

        x = st.selectbox(
            "X",
            cols
        )

        y = st.selectbox(
            "Y",
            cols
        )

        fig = line_chart(
            df,
            x,
            y
        )

        show_chart(
            fig,
            "line_builder"
        )

    elif chart_type == "Bar":

        x = st.selectbox(
            "Category",
            cols
        )

        y = st.selectbox(
            "Value",
            cols
        )

        fig = bar_chart(
            df,
            x,
            y
        )

        show_chart(
            fig,
            "bar_builder"
        )

    elif chart_type == "Box":

        y = st.selectbox(
            "Column",
            cols
        )

        fig = box_plot(
            df,
            y
        )

        show_chart(
            fig,
            "box_builder"
        )

    elif chart_type == "Violin":

        y = st.selectbox(
            "Column",
            cols
        )

        fig = violin_plot(
            df,
            y
        )

        show_chart(
            fig,
            "violin_builder"
        )

    elif chart_type == "Pie":

        names = st.selectbox(
            "Category",
            cols
        )

        values = st.selectbox(
            "Values",
            cols
        )

        fig = pie_chart(
            df,
            names,
            values
        )

        show_chart(
            fig,
            "pie_builder"
        )


# ==========================================================
# HUB
# ==========================================================

def visualization_hub(df):

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Dashboard",
            "Charts",
            "Correlation",
            "Explorer"
        ]
    )

    with tab1:
        dashboard_widgets(df)

    with tab2:
        interactive_chart_builder(df)

    with tab3:

        heatmap = correlation_heatmap(df)

        if heatmap is not None:

            show_chart(
                heatmap,
                "correlation_tab_heatmap"
            )

    with tab4:

        matrix = pairwise_scatter_matrix(df)

        if matrix is not None:

            show_chart(
                matrix,
                "scatter_matrix_explorer"
            )