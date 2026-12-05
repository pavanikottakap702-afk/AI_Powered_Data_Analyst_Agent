"""
Data Understanding Module
Analyzes dataset dimensions, columns, data types, missing values, duplicates,
and overall structure.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List


def get_dataset_overview(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes summary metrics for data understanding:
    - Dimensions (rows, cols)
    - Duplicate count and percentage
    - Total missing values and missing rate
    - Memory usage
    - Column type breakdown
    """
    total_rows = len(df)
    total_cols = len(df.columns)
    total_cells = total_rows * total_cols if total_rows > 0 else 0

    # Duplicates
    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = (duplicate_rows / total_rows * 100) if total_rows > 0 else 0.0

    # Missing values
    missing_cells = int(df.isna().sum().sum())
    missing_pct = (missing_cells / total_cells * 100) if total_cells > 0 else 0.0
    cols_with_missing = int((df.isna().sum() > 0).sum())

    # Memory usage
    mem_bytes = df.memory_usage(deep=True).sum()
    if mem_bytes < 1024:
        mem_str = f"{mem_bytes} B"
    elif mem_bytes < 1024 * 1024:
        mem_str = f"{mem_bytes / 1024:.2f} KB"
    else:
        mem_str = f"{mem_bytes / (1024 * 1024):.2f} MB"

    # Column type categorization
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    date_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()

    return {
        "rows": total_rows,
        "columns": total_cols,
        "total_cells": total_cells,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round(duplicate_pct, 2),
        "missing_cells": missing_cells,
        "missing_pct": round(missing_pct, 2),
        "cols_with_missing": cols_with_missing,
        "memory_usage": mem_str,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "date_cols": date_cols,
        "bool_cols": bool_cols,
        "num_cols_count": len(num_cols),
        "cat_cols_count": len(cat_cols),
        "date_cols_count": len(date_cols),
        "bool_cols_count": len(bool_cols),
    }


def get_column_details(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a detailed table per column:
    - Column Name
    - Inferred Type
    - Pandas Dtype
    - Non-Null Count
    - Missing Count
    - Missing %
    - Unique Values Count
    - Sample / Top Value
    """
    records = []
    total_rows = len(df)

    for col in df.columns:
        s = df[col]
        dtype_str = str(s.dtype)
        missing_count = int(s.isna().sum())
        missing_pct = round((missing_count / total_rows * 100), 2) if total_rows > 0 else 0.0
        unique_count = int(s.nunique(dropna=True))
        non_null_count = total_rows - missing_count

        # Inferred type
        if pd.api.types.is_numeric_dtype(s):
            inferred = "Numerical"
        elif pd.api.types.is_datetime64_any_dtype(s):
            inferred = "Datetime"
        elif pd.api.types.is_bool_dtype(s):
            inferred = "Boolean"
        elif unique_count == total_rows and total_rows > 1:
            inferred = "Unique ID / Text"
        else:
            inferred = "Categorical"

        # Sample value
        sample_val = s.dropna().iloc[0] if non_null_count > 0 else "N/A"
        if isinstance(sample_val, float):
            sample_str = f"{sample_val:.2f}"
        else:
            sample_str = str(sample_val)
            if len(sample_str) > 30:
                sample_str = sample_str[:27] + "..."

        records.append({
            "Column Name": col,
            "Type Category": inferred,
            "Pandas Dtype": dtype_str,
            "Non-Null Count": non_null_count,
            "Missing Count": missing_count,
            "Missing %": f"{missing_pct}%",
            "Unique Values": unique_count,
            "Sample Value": sample_str,
        })

    return pd.DataFrame(records)
