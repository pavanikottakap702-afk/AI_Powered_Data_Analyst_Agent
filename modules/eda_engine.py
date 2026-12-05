"""
Exploratory Data Analysis (EDA) Module
Calculates descriptive statistics, numerical and categorical profiles,
important aggregate measures (sum, mean, min, max, count),
correlation matrices, and outlier summaries.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional


def get_numerical_summary(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Returns extended statistical summary for numerical columns:
    Count, Mean, Std, Min, 25%, Median, 75%, Max, IQR, Skewness, Kurtosis.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        return None

    stats_list = []
    for col in num_cols:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        q25 = s.quantile(0.25)
        q75 = s.quantile(0.75)
        iqr = q75 - q25
        mean_val = s.mean()
        std_val = s.std() if len(s) > 1 else 0.0
        skew_val = s.skew() if len(s) > 2 else 0.0
        kurt_val = s.kurtosis() if len(s) > 3 else 0.0

        stats_list.append({
            "Column": col,
            "Count": len(s),
            "Mean": round(mean_val, 2),
            "Std Dev": round(std_val, 2),
            "Min": round(s.min(), 2),
            "25%": round(q25, 2),
            "Median (50%)": round(s.median(), 2),
            "75%": round(q75, 2),
            "Max": round(s.max(), 2),
            "Sum (Total)": round(s.sum(), 2),
            "IQR": round(iqr, 2),
            "Skewness": round(skew_val, 2),
            "Kurtosis": round(kurt_val, 2),
        })

    if not stats_list:
        return None
    return pd.DataFrame(stats_list).set_index("Column")


def get_categorical_summary(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Returns descriptive statistics for categorical columns:
    Count, Unique Values, Most Frequent Value (Mode), Frequency of Mode, % Mode.
    """
    cat_cols = df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
    if not cat_cols:
        return None

    records = []
    for col in cat_cols:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        val_counts = s.value_counts()
        top_val = val_counts.index[0] if not val_counts.empty else "N/A"
        top_freq = val_counts.iloc[0] if not val_counts.empty else 0
        top_pct = round((top_freq / len(s) * 100), 2) if len(s) > 0 else 0.0

        records.append({
            "Column": col,
            "Non-Null Count": len(s),
            "Unique Count": s.nunique(),
            "Most Frequent Value (Mode)": str(top_val),
            "Mode Frequency": top_freq,
            "Mode Dominance %": f"{top_pct}%",
        })

    if not records:
        return None
    return pd.DataFrame(records).set_index("Column")


def get_column_measures(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """
    Calculates key metrics for a given numerical column:
    Average, Minimum, Maximum, Total (Sum), Count, Median, Standard Deviation.
    """
    if col not in df.columns:
        return {}

    s = df[col].dropna()
    if not pd.api.types.is_numeric_dtype(s) or len(s) == 0:
        return {
            "Count": len(s),
            "Unique": s.nunique() if len(s) > 0 else 0,
            "Total": "N/A (Categorical)",
            "Average": "N/A",
            "Minimum": s.min() if len(s) > 0 else "N/A",
            "Maximum": s.max() if len(s) > 0 else "N/A",
        }

    return {
        "Count": int(len(s)),
        "Total": round(float(s.sum()), 2),
        "Average": round(float(s.mean()), 2),
        "Median": round(float(s.median()), 2),
        "Minimum": round(float(s.min()), 2),
        "Maximum": round(float(s.max()), 2),
        "Std Dev": round(float(s.std()), 2) if len(s) > 1 else 0.0,
    }


def get_correlation_matrix(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Computes correlation matrix between numerical columns.
    """
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        return None
    return num_df.corr().round(3)


def get_outliers_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies outliers using the standard Interquartile Range (IQR) method:
    Outlier if value < Q1 - 1.5*IQR or value > Q3 + 1.5*IQR.
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    records = []

    for col in num_cols:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q25 = s.quantile(0.25)
        q75 = s.quantile(0.75)
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr

        outliers = s[(s < lower_bound) | (s > upper_bound)]
        outlier_count = len(outliers)
        outlier_pct = round((outlier_count / len(s) * 100), 2)

        records.append({
            "Column": col,
            "Outlier Count": outlier_count,
            "Outlier %": f"{outlier_pct}%",
            "Lower Bound": round(lower_bound, 2),
            "Upper Bound": round(upper_bound, 2),
            "Min Found": round(s.min(), 2),
            "Max Found": round(s.max(), 2),
        })

    return pd.DataFrame(records)
