"""
Data Loader Module
Handles CSV and Excel file ingestion with automatic encoding detection,
sheet handling, and sample dataset provisioning.
"""

import os
import io
import pandas as pd
from typing import Tuple, Optional, Dict, Any


SAMPLE_DATASETS = {
    "🛍️ E-Commerce Product Sales": os.path.join("sample_data", "products_sales.csv"),
    "👥 Employee HR & Attrition": os.path.join("sample_data", "employee_attrition.csv"),
}


def load_dataset(file_obj_or_path, sheet_name: Optional[str] = None) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Loads dataset from uploaded file object or file path.
    Supports CSV and Excel (.xlsx, .xls).
    Returns (DataFrame, error_message).
    """
    try:
        if isinstance(file_obj_or_path, str):
            if not os.path.exists(file_obj_or_path):
                return None, f"File not found: {file_obj_or_path}"
            filename = file_obj_or_path.lower()
            if filename.endswith(".csv"):
                try:
                    df = pd.read_csv(file_obj_or_path, encoding="utf-8")
                except UnicodeDecodeError:
                    df = pd.read_csv(file_obj_or_path, encoding="latin1")
            elif filename.endswith((".xlsx", ".xls")):
                df = pd.read_excel(file_obj_or_path, sheet_name=sheet_name or 0)
            else:
                return None, "Unsupported file format. Please upload a .csv, .xlsx, or .xls file."
        else:
            filename = getattr(file_obj_or_path, "name", "").lower()
            if filename.endswith(".csv"):
                # Handle CSV
                try:
                    content = file_obj_or_path.getvalue()
                    try:
                        df = pd.read_csv(io.BytesIO(content), encoding="utf-8")
                    except UnicodeDecodeError:
                        df = pd.read_csv(io.BytesIO(content), encoding="latin1")
                except Exception as e:
                    return None, f"Failed to read CSV: {str(e)}"
            elif filename.endswith((".xlsx", ".xls")):
                # Handle Excel
                try:
                    content = file_obj_or_path.getvalue()
                    df = pd.read_excel(io.BytesIO(content), sheet_name=sheet_name or 0)
                except Exception as e:
                    return None, f"Failed to read Excel file: {str(e)}"
            else:
                return None, "Unsupported file format. Please provide a CSV or Excel file."

        # Basic validation
        if df is None or df.empty:
            return None, "The uploaded dataset is empty."

        # Strip whitespace from string column names
        df.columns = [str(c).strip() for c in df.columns]

        return df, None

    except Exception as e:
        return None, f"Unexpected error loading dataset: {str(e)}"


def get_excel_sheets(file_obj) -> list:
    """Returns list of sheet names if the file is an Excel workbook."""
    try:
        filename = getattr(file_obj, "name", "").lower()
        if filename.endswith((".xlsx", ".xls")):
            content = file_obj.getvalue()
            excel_file = pd.ExcelFile(io.BytesIO(content))
            return excel_file.sheet_names
    except Exception:
        pass
    return []
