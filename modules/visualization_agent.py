"""
Visualization Agent Module
Intelligently constructs interactive Plotly visualizations based on:
1. User question intent
2. Data Analysis Agent computed results (group aggregations, distributions, correlations, outliers)
3. Dataset schema properties
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, Optional, Tuple
from modules.visualizer import (
    COLOR_PALETTES,
    create_bar_chart,
    create_line_chart,
    create_pie_chart,
    create_scatter_plot,
    create_histogram,
    create_box_plot,
    create_correlation_heatmap
)


def generate_visualization_agent(
    df: pd.DataFrame,
    goal: Dict[str, Any],
    analysis_result: Dict[str, Any],
    palette: str = "Cyber Violet"
) -> Dict[str, Any]:
    """
    Visualization Agent:
    Inspects user goal and the outputs of the Data Analysis Agent,
    dynamically constructs the most informative and aesthetic Plotly chart.
    """
    if not goal.get("needs_chart", False) and goal.get("suggested_chart_type") in [None, "None"]:
        return {"figure": None, "chart_type": None, "description": "No visualization requested."}

    suggested_chart = goal.get("suggested_chart_type", "Bar Chart")
    result_df = analysis_result.get("result_df")
    tool_used = analysis_result.get("tool_used")
    entity_details = analysis_result.get("entity_details", {}) or {}

    colors = COLOR_PALETTES.get(palette, COLOR_PALETTES["Cyber Violet"])

    # 1. If result_df is available from group_and_aggregate
    if result_df is not None and isinstance(result_df, pd.DataFrame) and not result_df.empty:
        cols = list(result_df.columns)
        if len(cols) >= 2:
            x_col = cols[0]
            y_col = cols[1]

            if suggested_chart == "Pie Chart" and len(result_df) <= 8:
                fig = create_pie_chart(result_df, names_col=x_col, values_col=y_col, is_donut=True, palette=palette)
                return {
                    "figure": fig,
                    "chart_type": "Donut Chart",
                    "description": f"Donut chart showing proportional breakdown of {y_col} across {x_col}."
                }
            else:
                fig = create_bar_chart(
                    result_df,
                    x_col=x_col,
                    y_col=y_col,
                    agg_func="sum",
                    orientation="v",
                    palette=palette,
                    top_n=15
                )
                return {
                    "figure": fig,
                    "chart_type": "Bar Chart",
                    "description": f"Bar chart comparing {y_col} across {x_col} categories."
                }

    # 2. If Correlation Analysis
    if tool_used == "correlation_analysis" and entity_details:
        c1 = entity_details.get("col1")
        c2 = entity_details.get("col2")
        if c1 and c2 and c1 in df.columns and c2 in df.columns:
            fig = create_scatter_plot(df, x_col=c1, y_col=c2, add_trendline=True, palette=palette)
            return {
                "figure": fig,
                "chart_type": "Scatter Plot with Trendline",
                "description": f"Scatter plot illustrating relationship and regression trend between '{c1}' and '{c2}'."
            }

    # 3. If Anomaly / Outlier Analysis
    if tool_used == "detect_anomalies" and entity_details:
        col = entity_details.get("column")
        if col and col in df.columns:
            fig = create_box_plot(df, y_col=col, palette=palette)
            return {
                "figure": fig,
                "chart_type": "Box Plot",
                "description": f"Box plot highlighting data spread, quartiles, and extreme outlier records for '{col}'."
            }

    # 4. Fallback based on goal metrics
    metrics = goal.get("target_metrics", [])
    dims = goal.get("target_dimensions", [])
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if suggested_chart == "Histogram" and metrics:
        fig = create_histogram(df, col=metrics[0], palette=palette)
        return {
            "figure": fig,
            "chart_type": "Histogram",
            "description": f"Histogram distribution of '{metrics[0]}'."
        }

    if suggested_chart == "Box Plot" and metrics:
        fig = create_box_plot(df, y_col=metrics[0], palette=palette)
        return {
            "figure": fig,
            "chart_type": "Box Plot",
            "description": f"Box plot showing distribution and spread of '{metrics[0]}'."
        }

    if suggested_chart == "Line Chart" and metrics and dims:
        fig = create_line_chart(df, x_col=dims[0], y_col=metrics[0], palette=palette)
        return {
            "figure": fig,
            "chart_type": "Line Chart",
            "description": f"Line trend of '{metrics[0]}' across '{dims[0]}'."
        }

    if metrics and dims:
        fig = create_bar_chart(df, x_col=dims[0], y_col=metrics[0], agg_func="mean", palette=palette)
        return {
            "figure": fig,
            "chart_type": "Bar Chart",
            "description": f"Bar chart of average '{metrics[0]}' grouped by '{dims[0]}'."
        }

    # Default fallback
    if num_cols:
        fig = create_histogram(df, col=num_cols[0], palette=palette)
        return {
            "figure": fig,
            "chart_type": "Histogram",
            "description": f"Distribution of '{num_cols[0]}'."
        }

    return {"figure": None, "chart_type": None, "description": "Unable to create visual."}

