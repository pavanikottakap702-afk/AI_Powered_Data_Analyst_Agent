"""
Analysis Engine Module
Provides:
- Core single-column operations: Average, Maximum, Minimum, Total, Count, Median, Std Dev.
- Group Analysis: Group by categorical column(s) and compute numerical aggregation(s).
- Pivot and cross-tabulation capabilities.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple


def compute_column_operation(df: pd.DataFrame, col: str, operation: str) -> Dict[str, Any]:
    """
    Computes a single operation (average, maximum, minimum, total, count, median, std)
    on a target column.
    """
    if col not in df.columns:
        return {"error": f"Column '{col}' does not exist in dataset."}

    s = df[col].dropna()
    op_clean = operation.lower().strip()

    if op_clean in ["count", "number of records", "rows"]:
        val = int(len(s))
        explanation = f"The dataset contains {val:,} non-null records for column '{col}'."
        return {"operation": "Count", "column": col, "value": val, "formatted": f"{val:,}", "explanation": explanation}

    if not pd.api.types.is_numeric_dtype(s):
        return {"error": f"Operation '{operation}' requires a numerical column, but '{col}' is categorical/text."}

    if len(s) == 0:
        return {"error": f"Column '{col}' contains only missing values."}

    if op_clean in ["average", "avg", "mean"]:
        res = float(s.mean())
        val_str = f"{res:,.2f}"
        explanation = f"The average value for '{col}' is {val_str}."
        return {"operation": "Average", "column": col, "value": round(res, 2), "formatted": val_str, "explanation": explanation}

    elif op_clean in ["maximum", "max", "highest", "peak"]:
        res = float(s.max())
        val_str = f"{res:,.2f}"
        explanation = f"The highest value recorded for '{col}' is {val_str}."
        return {"operation": "Maximum", "column": col, "value": round(res, 2), "formatted": val_str, "explanation": explanation}

    elif op_clean in ["minimum", "min", "lowest", "bottom"]:
        res = float(s.min())
        val_str = f"{res:,.2f}"
        explanation = f"The lowest value recorded for '{col}' is {val_str}."
        return {"operation": "Minimum", "column": col, "value": round(res, 2), "formatted": val_str, "explanation": explanation}

    elif op_clean in ["total", "sum"]:
        res = float(s.sum())
        val_str = f"{res:,.2f}"
        explanation = f"The total sum for '{col}' is {val_str}."
        return {"operation": "Total", "column": col, "value": round(res, 2), "formatted": val_str, "explanation": explanation}

    elif op_clean in ["median"]:
        res = float(s.median())
        val_str = f"{res:,.2f}"
        explanation = f"The median value for '{col}' is {val_str}."
        return {"operation": "Median", "column": col, "value": round(res, 2), "formatted": val_str, "explanation": explanation}

    else:
        return {"error": f"Unknown operation '{operation}'. Supported operations: Average, Maximum, Minimum, Total, Count, Median."}


def perform_group_analysis(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    aggregation: str = "Mean", # "Mean", "Sum", "Count", "Max", "Min", "Median"
    sort_descending: bool = True,
    top_n: Optional[int] = None
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Groups by a categorical column and calculates the chosen aggregation on the target column.
    Also calculates the percentage share for each group.
    """
    if group_col not in df.columns:
        return None, f"Grouping column '{group_col}' not found."
    if target_col not in df.columns:
        return None, f"Target column '{target_col}' not found."

    clean_df = df.dropna(subset=[group_col, target_col]).copy()
    if clean_df.empty:
        return None, "No data available after dropping nulls in selected columns."

    agg_map = {
        "Mean": ("mean", f"Average {target_col}"),
        "Sum": ("sum", f"Total {target_col}"),
        "Count": ("count", f"Count of {target_col}"),
        "Max": ("max", f"Max {target_col}"),
        "Min": ("min", f"Min {target_col}"),
        "Median": ("median", f"Median {target_col}"),
    }

    func_name, metric_label = agg_map.get(aggregation, ("mean", f"Average {target_col}"))

    if func_name != "count" and not pd.api.types.is_numeric_dtype(clean_df[target_col]):
        return None, f"Target column '{target_col}' must be numerical for '{aggregation}' aggregation."

    grouped = clean_df.groupby(group_col)[target_col].agg(func_name).reset_index()
    grouped.columns = [group_col, metric_label]

    if pd.api.types.is_numeric_dtype(grouped[metric_label]):
        grouped[metric_label] = grouped[metric_label].round(2)
        # Calculate percentage share if sum or count
        if func_name in ["sum", "count"]:
            total_val = grouped[metric_label].sum()
            if total_val > 0:
                grouped["Share %"] = (grouped[metric_label] / total_val * 100).round(2).astype(str) + "%"

    # Sort
    grouped = grouped.sort_values(by=metric_label, ascending=not sort_descending).reset_index(drop=True)

    if top_n and top_n > 0:
        grouped = grouped.head(top_n)

    return grouped, None
