"""
Automated Insight Generation Module
Generates human-readable, executive-ready insights:
- High and low values (with associated entities)
- Key business patterns & trends
- Significant correlations
- Categorical dominance
- Distribution skewness & anomalies / outliers
- Data completeness & quality health rating
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional


def generate_executive_insights(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Synthesizes the dataset into high-impact key findings with badges,
    titles, descriptions, and metric tags.
    """
    insights: List[Dict[str, Any]] = []

    if df.empty:
        return insights

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    total_rows = len(df)

    # 1. Data Quality & Health Score
    missing_pct = (df.isna().sum().sum() / (total_rows * len(df.columns)) * 100) if total_rows > 0 else 0
    dup_count = int(df.duplicated().sum())

    health_score = max(0, int(100 - (missing_pct * 2) - (dup_count / total_rows * 50 if total_rows > 0 else 0)))
    health_status = "Excellent" if health_score >= 90 else "Good" if health_score >= 75 else "Needs Cleaning"

    insights.append({
        "type": "health",
        "icon": "🛡️",
        "badge": f"Data Health: {health_score}/100 ({health_status})",
        "title": "Dataset Quality & Integrity Check",
        "description": (
            f"The dataset contains {total_rows:,} rows across {len(df.columns)} columns. "
            f"Missing data represents {missing_pct:.2f}% of all cells, and {dup_count} duplicate record(s) were identified."
        ),
        "highlight": f"{health_score}% Cleanliness"
    })

    # Find candidate "Name" or "Entity" column if any
    entity_col = None
    for c in cat_cols:
        c_lower = c.lower()
        if any(keyword in c_lower for keyword in ["name", "product", "item", "title", "employee", "customer", "id", "city"]):
            entity_col = c
            break

    # 2. Extreme Values (Highs & Lows) for Key Numerical Columns
    for col in num_cols[:3]:  # Top 3 numerical columns
        s = df[col].dropna()
        if len(s) == 0:
            continue
        max_idx = s.idxmax()
        min_idx = s.idxmin()
        max_val = s.loc[max_idx]
        min_val = s.loc[min_idx]

        entity_max_str = f" for '{df.loc[max_idx, entity_col]}'" if entity_col and entity_col in df.columns else ""
        entity_min_str = f" for '{df.loc[min_idx, entity_col]}'" if entity_col and entity_col in df.columns else ""

        insights.append({
            "type": "extremes",
            "icon": "⭐",
            "badge": f"Extremes: {col}",
            "title": f"Peak and Baseline Performance for '{col}'",
            "description": (
                f"The highest value recorded for **{col}** is **{max_val:,.2f}**{entity_max_str}. "
                f"Conversely, the lowest value is **{min_val:,.2f}**{entity_min_str}. "
                f"Average across all records stands at **{s.mean():,.2f}**."
            ),
            "highlight": f"Range: {min_val:,.2f} to {max_val:,.2f}"
        })

    # 3. Categorical Dominance
    for col in cat_cols[:2]:
        s = df[col].dropna()
        if len(s) == 0 or s.nunique() <= 1:
            continue
        vc = s.value_counts()
        top_name = vc.index[0]
        top_count = vc.iloc[0]
        pct = (top_count / len(s)) * 100

        if pct >= 25:
            insights.append({
                "type": "category",
                "icon": "📊",
                "badge": f"Market Concentration: {col}",
                "title": f"'{top_name}' Dominates '{col}'",
                "description": (
                    f"'{top_name}' represents the largest segment in **{col}**, accounting for "
                    f"**{top_count:,} records ({pct:.1f}%)** of all observed entries. "
                    f"There are {s.nunique()} distinct categories in total."
                ),
                "highlight": f"{pct:.1f}% Dominance"
            })

    # 4. Correlation Discovery
    if len(num_cols) >= 2:
        corr_matrix = df[num_cols].corr()
        found_corr = False
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                c1, c2 = num_cols[i], num_cols[j]
                r = corr_matrix.loc[c1, c2]
                if abs(r) >= 0.65 and not np.isnan(r):
                    found_corr = True
                    direction = "positive" if r > 0 else "inverse (negative)"
                    strength = "very strong" if abs(r) >= 0.85 else "strong"
                    insights.append({
                        "type": "correlation",
                        "icon": "🔗",
                        "badge": f"Correlation: {c1} & {c2}",
                        "title": f"{strength.title()} {direction.title()} Relationship",
                        "description": (
                            f"A {strength} {direction} correlation (Pearson r = **{r:.2f}**) was discovered "
                            f"between **{c1}** and **{c2}**. Higher values in {c1} tend to "
                            f"{'increase' if r > 0 else 'decrease'} alongside {c2}."
                        ),
                        "highlight": f"r = {r:.2f}"
                    })
                    break
            if found_corr:
                break

    # 5. Outliers / Anomalies
    for col in num_cols[:3]:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q25 = s.quantile(0.25)
        q75 = s.quantile(0.75)
        iqr = q75 - q25
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr
        outliers = s[(s < lower) | (s > upper)]
        if len(outliers) > 0:
            outlier_pct = len(outliers) / len(s) * 100
            insights.append({
                "type": "anomaly",
                "icon": "⚠️",
                "badge": f"Anomaly Alert: {col}",
                "title": f"Statistical Outliers Detected in '{col}'",
                "description": (
                    f"Found **{len(outliers)} outlier(s)** ({outlier_pct:.1f}% of data) in **{col}** "
                    f"outside the expected normal bounds [{lower:,.2f}, {upper:,.2f}]. "
                    f"Extreme values include: {', '.join([f'{v:,.2f}' for v in outliers.iloc[:3]])}."
                ),
                "highlight": f"{len(outliers)} Outlier(s)"
            })

    # 6. Distribution Skewness
    for col in num_cols[:2]:
        s = df[col].dropna()
        if len(s) > 3:
            skew = s.skew()
            if abs(skew) > 1.0:
                skew_dir = "right (positively skewed)" if skew > 0 else "left (negatively skewed)"
                mean_vs_median = "mean is notably higher than the median" if skew > 0 else "mean is notably lower than the median"
                insights.append({
                    "type": "distribution",
                    "icon": "📈",
                    "badge": f"Distribution: {col}",
                    "title": f"Skewed Distribution in '{col}'",
                    "description": (
                        f"The distribution of **{col}** is heavily skewed to the {skew_dir} (skewness = {skew:.2f}). "
                        f"This means the {mean_vs_median} (Mean: {s.mean():,.2f} vs Median: {s.median():,.2f}), "
                        f"signaling the presence of high-impact tail values."
                    ),
                    "highlight": f"Skew = {skew:.2f}"
                })

    return insights
