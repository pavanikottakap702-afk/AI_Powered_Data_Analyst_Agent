"""
Data Visualization Module
Generates interactive Plotly figures for:
- Bar Chart
- Line Chart
- Pie Chart / Donut Chart
- Scatter Plot
- Histogram / Distribution
- Box Plot
- Correlation Heatmap
Includes smart automatic column recommendation based on data types.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Optional, Tuple


# Sleek modern color palettes
COLOR_PALETTES = {
    "Cyber Violet": ["#6366F1", "#8B5CF6", "#EC4899", "#3B82F6", "#10B981", "#F59E0B", "#EF4444"],
    "Emerald Mint": ["#10B981", "#059669", "#047857", "#34D399", "#6EE7B7", "#A7F3D0", "#14B8A6"],
    "Ocean Blue": ["#0284C7", "#0ea5e9", "#38bdf8", "#7dd3fc", "#0369a1", "#075985", "#0c4a6e"],
    "Sunset Warm": ["#F43F5E", "#FB7185", "#F97316", "#FBBF24", "#F472B6", "#D946EF", "#E11D48"],
    "Monochrome Dark": ["#1E293B", "#334155", "#475569", "#64748B", "#94A3B8", "#CBD5E1"],
}

DEFAULT_TEMPLATE = "plotly_white"


def auto_recommend_chart_and_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Intelligently analyzes DataFrame column types and suggests:
    - Recommended chart type
    - Default X column
    - Default Y column
    - Default Color/Hue column
    - Explanation of recommendation
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
    date_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()

    rec = {
        "chart_type": "Bar Chart",
        "x_col": None,
        "y_col": None,
        "color_col": None,
        "reason": "Default view"
    }

    # Scenario 1: Date column + Numerical column -> Line Chart
    if date_cols and num_cols:
        rec["chart_type"] = "Line Chart"
        rec["x_col"] = date_cols[0]
        rec["y_col"] = num_cols[0]
        rec["reason"] = f"Detected time-series data: plotting trend of '{num_cols[0]}' over '{date_cols[0]}'."
        return rec

    # Scenario 2: Categorical (low cardinality <= 15) + Numerical -> Bar Chart
    suitable_cats = [c for c in cat_cols if 1 < df[c].nunique() <= 20]
    if suitable_cats and num_cols:
        rec["chart_type"] = "Bar Chart"
        rec["x_col"] = suitable_cats[0]
        rec["y_col"] = num_cols[0]
        rec["reason"] = f"Comparing numerical values of '{num_cols[0]}' across categories in '{suitable_cats[0]}'."
        return rec

    # Scenario 3: At least 2 numerical columns -> Scatter Plot
    if len(num_cols) >= 2:
        rec["chart_type"] = "Scatter Plot"
        rec["x_col"] = num_cols[0]
        rec["y_col"] = num_cols[1]
        if suitable_cats:
            rec["color_col"] = suitable_cats[0]
        rec["reason"] = f"Examining correlation and distribution between '{num_cols[0]}' and '{num_cols[1]}'."
        return rec

    # Scenario 4: Single categorical with <= 7 categories -> Pie Chart
    small_cats = [c for c in cat_cols if 2 <= df[c].nunique() <= 7]
    if small_cats:
        rec["chart_type"] = "Pie Chart"
        rec["x_col"] = small_cats[0]
        rec["y_col"] = num_cols[0] if num_cols else None
        rec["reason"] = f"Proportion breakdown across '{small_cats[0]}'."
        return rec

    # Scenario 5: Single numerical -> Histogram
    if num_cols:
        rec["chart_type"] = "Histogram"
        rec["x_col"] = num_cols[0]
        rec["reason"] = f"Analyzing frequency distribution of '{num_cols[0]}'."
        return rec

    return rec


def create_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    agg_func: str = "sum",  # "sum", "mean", "count"
    orientation: str = "v",
    palette: str = "Cyber Violet",
    top_n: Optional[int] = None
) -> go.Figure:
    """Generates an interactive Bar Chart with optional aggregation and Top-N filter."""
    colors = COLOR_PALETTES.get(palette, COLOR_PALETTES["Cyber Violet"])
    plot_df = df.copy()

    if y_col and y_col in plot_df.columns and pd.api.types.is_numeric_dtype(plot_df[y_col]):
        if agg_func == "mean":
            agg_df = plot_df.groupby(x_col, as_index=False)[y_col].mean().round(2)
            title = f"Average {y_col} by {x_col}"
        elif agg_func == "count":
            agg_df = plot_df.groupby(x_col, as_index=False)[y_col].count()
            title = f"Count of {y_col} by {x_col}"
        else:
            agg_df = plot_df.groupby(x_col, as_index=False)[y_col].sum().round(2)
            title = f"Total {y_col} by {x_col}"

        # Sort descending
        agg_df = agg_df.sort_values(by=y_col, ascending=False)
        if top_n and top_n > 0:
            agg_df = agg_df.head(top_n)
            title += f" (Top {top_n})"

        if orientation == "h":
            fig = px.bar(
                agg_df, x=y_col, y=x_col, orientation="h",
                color=y_col, color_continuous_scale="Purples",
                title=title, template=DEFAULT_TEMPLATE,
                text_auto=True
            )
        else:
            fig = px.bar(
                agg_df, x=x_col, y=y_col,
                color=x_col, color_discrete_sequence=colors,
                title=title, template=DEFAULT_TEMPLATE,
                text_auto=True
            )
    else:
        # Categorical count
        val_counts = plot_df[x_col].value_counts().reset_index()
        val_counts.columns = [x_col, "Count"]
        if top_n and top_n > 0:
            val_counts = val_counts.head(top_n)
        title = f"Distribution / Frequency of {x_col}"

        fig = px.bar(
            val_counts, x=x_col, y="Count",
            color=x_col, color_discrete_sequence=colors,
            title=title, template=DEFAULT_TEMPLATE,
            text_auto=True
        )

    fig.update_layout(
        title_font_size=16,
        showlegend=False,
        margin=dict(l=40, r=40, t=50, b=40),
        hovermode="closest"
    )
    return fig


def create_line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    palette: str = "Cyber Violet",
    show_markers: bool = True
) -> go.Figure:
    """Generates an interactive Line Chart."""
    colors = COLOR_PALETTES.get(palette, COLOR_PALETTES["Cyber Violet"])
    plot_df = df.copy()
    if pd.api.types.is_numeric_dtype(plot_df[x_col]) or pd.api.types.is_datetime64_any_dtype(plot_df[x_col]):
        plot_df = plot_df.sort_values(by=x_col)

    fig = px.line(
        plot_df, x=x_col, y=y_col,
        color=color_col if color_col in plot_df.columns else None,
        color_discrete_sequence=colors,
        markers=show_markers,
        title=f"Trend Analysis: {y_col} across {x_col}",
        template=DEFAULT_TEMPLATE
    )
    fig.update_layout(
        title_font_size=16,
        margin=dict(l=40, r=40, t=50, b=40),
        hovermode="x unified"
    )
    return fig


def create_pie_chart(
    df: pd.DataFrame,
    names_col: str,
    values_col: Optional[str] = None,
    is_donut: bool = True,
    palette: str = "Cyber Violet"
) -> go.Figure:
    """Generates an interactive Pie / Donut Chart."""
    colors = COLOR_PALETTES.get(palette, COLOR_PALETTES["Cyber Violet"])
    plot_df = df.copy()

    if values_col and values_col in plot_df.columns and pd.api.types.is_numeric_dtype(plot_df[values_col]):
        agg_df = plot_df.groupby(names_col, as_index=False)[values_col].sum()
        val_name = values_col
        title = f"Proportion of {values_col} by {names_col}"
    else:
        agg_df = plot_df[names_col].value_counts().reset_index()
        agg_df.columns = [names_col, "Count"]
        val_name = "Count"
        title = f"Distribution of Records by {names_col}"

    fig = px.pie(
        agg_df, names=names_col, values=val_name,
        hole=0.45 if is_donut else 0.0,
        color_discrete_sequence=colors,
        title=title,
        template=DEFAULT_TEMPLATE
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        title_font_size=16,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def create_scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    size_col: Optional[str] = None,
    add_trendline: bool = False,
    palette: str = "Cyber Violet"
) -> go.Figure:
    """Generates an interactive Scatter Plot with optional trendline and bubble sizing."""
    colors = COLOR_PALETTES.get(palette, COLOR_PALETTES["Cyber Violet"])
    plot_df = df.dropna(subset=[x_col, y_col]).copy()

    # Gracefully check if statsmodels is available for OLS trendline
    has_statsmodels = False
    if add_trendline:
        try:
            import statsmodels.api
            has_statsmodels = True
        except ImportError:
            has_statsmodels = False

    fig = px.scatter(
        plot_df, x=x_col, y=y_col,
        color=color_col if color_col in plot_df.columns else None,
        size=size_col if size_col in plot_df.columns and pd.api.types.is_numeric_dtype(plot_df[size_col]) else None,
        color_discrete_sequence=colors,
        trendline="ols" if (add_trendline and has_statsmodels) else None,
        title=f"Scatter Relationship: {y_col} vs {x_col}",
        template=DEFAULT_TEMPLATE,
        opacity=0.85
    )

    # If trendline was requested but statsmodels was absent, add numpy OLS line
    if add_trendline and not has_statsmodels and len(plot_df) >= 2:
        try:
            x_vals = plot_df[x_col].astype(float)
            y_vals = plot_df[y_col].astype(float)
            m, b = np.polyfit(x_vals, y_vals, 1)
            x_sorted = np.sort(x_vals)
            y_fit = m * x_sorted + b
            fig.add_trace(go.Scatter(
                x=x_sorted, y=y_fit,
                mode="lines",
                name="Trendline (OLS)",
                line=dict(color="#EF4444", dash="dash")
            ))
        except Exception:
            pass

    fig.update_layout(
        title_font_size=16,
        margin=dict(l=40, r=40, t=50, b=40),
        hovermode="closest"
    )
    return fig


def create_histogram(
    df: pd.DataFrame,
    col: str,
    nbins: int = 20,
    color_col: Optional[str] = None,
    palette: str = "Cyber Violet"
) -> go.Figure:
    """Generates a Histogram / Distribution plot for a numerical column."""
    colors = COLOR_PALETTES.get(palette, COLOR_PALETTES["Cyber Violet"])
    fig = px.histogram(
        df, x=col,
        color=color_col if color_col in df.columns else None,
        nbins=nbins,
        marginal="box",  # adds box plot margin
        color_discrete_sequence=colors,
        title=f"Distribution & Spread of {col}",
        template=DEFAULT_TEMPLATE,
        opacity=0.8
    )
    fig.update_layout(
        title_font_size=16,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def create_box_plot(
    df: pd.DataFrame,
    y_col: str,
    x_col: Optional[str] = None,
    palette: str = "Cyber Violet"
) -> go.Figure:
    """Generates a Box Plot to show median, quartiles, and outliers."""
    colors = COLOR_PALETTES.get(palette, COLOR_PALETTES["Cyber Violet"])
    fig = px.box(
        df, y=y_col, x=x_col if x_col in df.columns else None,
        color=x_col if x_col in df.columns else None,
        color_discrete_sequence=colors,
        title=f"Box Plot & Outliers: {y_col}" + (f" by {x_col}" if x_col else ""),
        template=DEFAULT_TEMPLATE,
        points="all"  # Show all sample points
    )
    fig.update_layout(
        title_font_size=16,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def create_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Generates an annotated Heatmap for the correlation matrix."""
    fig = px.imshow(
        corr_df,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        range_color=[-1, 1],
        title="Numerical Features Correlation Heatmap",
        template=DEFAULT_TEMPLATE
    )
    fig.update_layout(
        title_font_size=16,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig
