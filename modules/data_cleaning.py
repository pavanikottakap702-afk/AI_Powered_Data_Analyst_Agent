"""
Automated Data Cleaning Module
Handles duplicate removal, missing value imputation (numerical & categorical),
whitespace trimming, data type conversions, and provides an audit log.
"""

import io
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any


def clean_dataset(
    df: pd.DataFrame,
    remove_duplicates: bool = True,
    num_strategy: str = "median",       # "mean", "median", "zero", "drop", "none"
    cat_strategy: str = "mode",         # "mode", "unknown", "drop", "none"
    trim_strings: bool = True,
    drop_all_na_cols: bool = True,
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """
    Cleans the given DataFrame and returns:
    (cleaned_df, audit_log, summary_stats)
    """
    cleaned_df = df.copy()
    audit_log: List[str] = []

    initial_rows = len(cleaned_df)
    initial_cols = len(cleaned_df.columns)
    initial_missing = int(cleaned_df.isna().sum().sum())
    initial_duplicates = int(cleaned_df.duplicated().sum())

    # 1. Trim strings if requested
    if trim_strings:
        trimmed_cols = 0
        for col in cleaned_df.select_dtypes(include=["object", "string"]).columns:
            cleaned_df[col] = cleaned_df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
            trimmed_cols += 1
        if trimmed_cols > 0:
            audit_log.append(f"Trimmed leading/trailing whitespaces in {trimmed_cols} text column(s).")

    # 2. Drop completely empty columns
    if drop_all_na_cols:
        all_na_cols = cleaned_df.columns[cleaned_df.isna().all()].tolist()
        if all_na_cols:
            cleaned_df.drop(columns=all_na_cols, inplace=True)
            audit_log.append(f"Dropped {len(all_na_cols)} completely empty column(s): {', '.join(all_na_cols)}.")

    # 3. Handle Duplicates
    if remove_duplicates and initial_duplicates > 0:
        cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
        audit_log.append(f"Removed {initial_duplicates} duplicate record(s). Row count changed from {initial_rows} to {len(cleaned_df)}.")
    elif remove_duplicates:
        audit_log.append("Duplicate check: No duplicate records found in the dataset.")

    # 4. Handle Missing Numerical Values
    num_cols = cleaned_df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        missing_count = int(cleaned_df[col].isna().sum())
        if missing_count > 0:
            if num_strategy == "mean":
                fill_val = cleaned_df[col].mean()
                cleaned_df[col] = cleaned_df[col].fillna(fill_val)
                audit_log.append(f"Filled {missing_count} missing value(s) in numerical column '{col}' with Mean ({fill_val:.2f}).")
            elif num_strategy == "median":
                fill_val = cleaned_df[col].median()
                cleaned_df[col] = cleaned_df[col].fillna(fill_val)
                audit_log.append(f"Filled {missing_count} missing value(s) in numerical column '{col}' with Median ({fill_val:.2f}).")
            elif num_strategy == "zero":
                cleaned_df[col] = cleaned_df[col].fillna(0)
                audit_log.append(f"Filled {missing_count} missing value(s) in numerical column '{col}' with Zero (0).")
            elif num_strategy == "drop":
                cleaned_df = cleaned_df.dropna(subset=[col]).reset_index(drop=True)
                audit_log.append(f"Dropped {missing_count} row(s) containing missing values in '{col}'.")
            elif num_strategy == "none":
                audit_log.append(f"Left {missing_count} missing value(s) intact in numerical column '{col}'.")

    # 5. Handle Missing Categorical Values
    cat_cols = cleaned_df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    for col in cat_cols:
        missing_count = int(cleaned_df[col].isna().sum())
        if missing_count > 0:
            if cat_strategy == "mode":
                mode_series = cleaned_df[col].mode(dropna=True)
                if not mode_series.empty:
                    fill_val = mode_series.iloc[0]
                    cleaned_df[col] = cleaned_df[col].fillna(fill_val)
                    audit_log.append(f"Filled {missing_count} missing value(s) in categorical column '{col}' with Mode ('{fill_val}').")
                else:
                    cleaned_df[col] = cleaned_df[col].fillna("Unknown")
                    audit_log.append(f"Filled {missing_count} missing value(s) in categorical column '{col}' with 'Unknown'.")
            elif cat_strategy == "unknown":
                cleaned_df[col] = cleaned_df[col].fillna("Unknown")
                audit_log.append(f"Filled {missing_count} missing value(s) in categorical column '{col}' with label 'Unknown'.")
            elif cat_strategy == "drop":
                cleaned_df = cleaned_df.dropna(subset=[col]).reset_index(drop=True)
                audit_log.append(f"Dropped {missing_count} row(s) with missing values in categorical column '{col}'.")
            elif cat_strategy == "none":
                audit_log.append(f"Left {missing_count} missing value(s) intact in categorical column '{col}'.")

    final_rows = len(cleaned_df)
    final_cols = len(cleaned_df.columns)
    final_missing = int(cleaned_df.isna().sum().sum())
    final_duplicates = int(cleaned_df.duplicated().sum())

    summary_stats = {
        "initial_rows": initial_rows,
        "final_rows": final_rows,
        "rows_removed": initial_rows - final_rows,
        "initial_cols": initial_cols,
        "final_cols": final_cols,
        "initial_missing": initial_missing,
        "final_missing": final_missing,
        "missing_resolved": initial_missing - final_missing,
        "initial_duplicates": initial_duplicates,
        "final_duplicates": final_duplicates,
    }

    return cleaned_df, audit_log, summary_stats


def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    """Converts DataFrame to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


def convert_df_to_excel(df: pd.DataFrame) -> bytes:
    """Converts DataFrame to Excel bytes for download."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cleaned_Data")
    return output.getvalue()
