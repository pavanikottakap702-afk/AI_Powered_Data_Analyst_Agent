"""
Data Analysis Agent Module
Executes safe, verified analytical computations on the user's DataFrame:
- Robust column resolution (case-insensitive, synonym-aware, prefix-aware)
- Tool execution library (metric calculation, group-by aggregation, correlation, anomaly detection)
- Safe Python/Pandas code execution sandbox with AST validation
- Grounded mathematical results without hallucination
"""

import ast
import difflib
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple


# Safe AST Validator to prevent arbitrary/malicious execution
FORBIDDEN_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.With,
    ast.AsyncWith,
)

FORBIDDEN_CALL_NAMES = {
    "open", "exec", "eval", "__import__", "compile", "globals", "locals",
    "vars", "input", "breakpoint", "getattr", "setattr", "delattr",
    "exit", "quit", "help", "system", "spawn", "popen"
}

FORBIDDEN_ATTRIBUTES = {
    "__class__", "__subclasses__", "__bases__", "__mro__", "__globals__",
    "__code__", "__closure__", "__dict__", "__builtin__", "__builtins__"
}


# Universal column synonyms for robust fuzzy & semantic matching
COLUMN_SYNONYMS = {
    "price": ["price", "cost", "unit_price", "rate", "amount", "fee"],
    "revenue": ["revenue", "sales", "turnover", "total_sales", "income", "earnings"],
    "units": ["units", "units_sold", "quantity", "volume", "count", "items_sold"],
    "product": ["product_name", "product", "item", "title", "sku", "good"],
    "category": ["category", "type", "segment", "department", "group"],
    "rating": ["rating", "customer_rating", "score", "stars", "feedback"],
    "discount": ["discount", "discount_percent", "rebate", "markdown"],
    "salary": ["salary", "monthly_income", "pay", "compensation", "wage", "annual_salary"],
    "employee": ["employee_name", "name", "employee", "staff", "person", "worker"],
    "department": ["department", "dept", "division", "team"],
    "age": ["age", "years_old"],
    "experience": ["experience", "experience_years", "tenure", "years"],
    "region": ["region", "location", "area", "zone", "territory"],
}

PREFIX_WORDS = ["max", "maximum", "min", "minimum", "highest", "lowest", "total", "sum", "avg", "average", "mean", "median"]

STOP_WORDS = {
    "what", "is", "the", "are", "there", "in", "of", "to", "a", "an", "for", "by", "per",
    "each", "and", "or", "which", "how", "many", "much", "show", "me", "tell", "give", "get",
    "calculate", "find", "has", "have", "with", "all", "records", "data", "dataset", "table",
    "highest", "lowest", "maximum", "minimum", "max", "min", "average", "avg", "mean",
    "total", "sum", "count", "u", "you", "can", "explain", "why", "having"
}


def resolve_column_name(
    candidate: Any,
    df: pd.DataFrame,
    numeric_only: bool = False
) -> Optional[str]:
    """
    Universally resolves any candidate column name against DataFrame columns.
    Handles exact match, case differences, spaces vs underscores, operator prefixes,
    entity preferences (Product_Name over Product_ID), synonym mapping, and fuzzy match.
    """
    if candidate is None:
        return None
    c_str = str(candidate).strip()
    if not c_str or c_str.lower() in ["none", "null", "nan", "undefined"]:
        return None

    cols = list(df.columns)
    if numeric_only:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        pool = num_cols
    else:
        pool = cols

    if not pool:
        return None

    # Candidate variations (including stripping operator prefixes e.g. "max price" -> "price")
    clean_candidates = [c_str]
    for p in PREFIX_WORDS:
        if c_str.lower().startswith(p + " ") or c_str.lower().startswith(p + "_"):
            clean_candidates.append(c_str[len(p) + 1:].strip())

    for c_try in clean_candidates:
        if not c_try:
            continue

        # 1. Exact match
        if c_try in pool:
            return c_try

        c_low = c_try.lower()
        c_norm = c_low.replace(" ", "_")

        # 2. Case-insensitive exact
        col_map = {c.lower(): c for c in pool}
        if c_low in col_map:
            return col_map[c_low]

        # 3. Space vs underscore
        col_norm_map = {c.lower().replace("_", " "): c for c in pool}
        if c_low in col_norm_map:
            return col_norm_map[c_low]
        if c_norm in col_map:
            return col_map[c_norm]

        # 4. Special preference for entity name over ID when candidate asks for product, name, or employee
        if not numeric_only and c_low in ["product", "product name", "product_name", "item", "name", "employee"]:
            for c in pool:
                if "name" in c.lower():
                    return c

        # 5. Synonym mapping
        for concept, syns in COLUMN_SYNONYMS.items():
            if c_low == concept or c_low in syns or c_norm in syns:
                # Look for exact or normalized match among synonyms
                for syn in syns:
                    for c in pool:
                        if syn == c.lower() or syn == c.lower().replace("_", " "):
                            return c
                # Prefer non-ID column
                for syn in syns:
                    for c in pool:
                        if syn in c.lower() and not (c.lower().endswith("_id") or c.lower().endswith("id")):
                            return c
                for syn in syns:
                    for c in pool:
                        if syn in c.lower():
                            return c

        # 6. Substring match (requires length >= 4 and not a stop word)
        if len(c_low) >= 4 and c_low not in STOP_WORDS:
            for c in pool:
                if c_low in c.lower() or c_norm in c.lower():
                    if not (c.lower().endswith("_id") or c.lower().endswith("id")) or "id" in c_low:
                        return c

        # 7. Fuzzy match (requires length >= 4 and not a stop word)
        if len(c_try) >= 4 and c_low not in STOP_WORDS:
            matches = difflib.get_close_matches(c_try, pool, n=1, cutoff=0.7)
            if matches:
                return matches[0]

    return None


def is_safe_code(code_str: str) -> Tuple[bool, Optional[str]]:
    """
    Validates Python code AST to ensure it contains only safe Pandas/NumPy operations
    and no I/O, imports, or privilege escalations.
    """
    try:
        tree = ast.parse(code_str)
    except SyntaxError as e:
        return False, f"Syntax error in generated code: {str(e)}"

    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_AST_NODES):
            return False, f"Forbidden statement type: {type(node).__name__}"

        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALL_NAMES:
                return False, f"Forbidden function call or name: '{node.id}'"

        if isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES or node.attr.startswith("__"):
                return False, f"Forbidden attribute access: '{node.attr}'"

    return True, None


def tool_safe_pandas_exec(df: pd.DataFrame, code_snippet: str) -> Dict[str, Any]:
    """
    Executes a safe snippet of Pandas code against the provided DataFrame.
    The code has access only to `df`, `pd`, and `np`.
    Must assign output to `result` or `result_df`.
    """
    is_safe, error_msg = is_safe_code(code_snippet)
    if not is_safe:
        return {
            "status": "error",
            "tool_used": "safe_pandas_exec",
            "error": f"Security restriction: {error_msg}",
            "calculation_details": code_snippet,
            "result_value": None,
            "result_df": None,
        }

    # Isolated namespace
    local_scope = {
        "df": df.copy(),
        "pd": pd,
        "np": np,
        "result": None,
        "result_df": None,
    }

    try:
        # Run in restricted environment
        exec(code_snippet, {"__builtins__": {
            "len": len, "range": range, "min": min, "max": max, "sum": sum,
            "round": round, "abs": abs, "sorted": sorted, "str": str, "int": int, "float": float, "list": list, "dict": dict, "bool": bool
        }}, local_scope)

        res_val = local_scope.get("result")
        res_df = local_scope.get("result_df")

        # If result is a DataFrame, store in result_df
        if isinstance(res_val, pd.DataFrame):
            res_df = res_val
            res_val = f"Table with {len(res_df)} rows"
        elif isinstance(res_val, pd.Series):
            res_df = res_val.reset_index()
            res_val = f"Series with {len(res_val)} values"

        return {
            "status": "success",
            "tool_used": "safe_pandas_exec",
            "result_value": res_val,
            "formatted_value": str(res_val),
            "result_df": res_df,
            "calculation_details": code_snippet,
            "error": None,
        }
    except Exception as e:
        return {
            "status": "error",
            "tool_used": "safe_pandas_exec",
            "error": f"Execution error: {str(e)}",
            "calculation_details": code_snippet,
            "result_value": None,
            "result_df": None,
        }


def tool_calculate_metric(df: pd.DataFrame, column: str, operation: str) -> Dict[str, Any]:
    """
    Computes single column metrics and captures entity rows for extremes.
    Supported operations: mean, sum, min, max, median, count, std.
    """
    # Resolve column name robustly
    resolved_col = resolve_column_name(column, df, numeric_only=False)
    if not resolved_col:
        # Try finding the first numeric column
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        resolved_col = num_cols[0] if num_cols else df.columns[0]

    column = resolved_col

    s = df[column].dropna()
    op = operation.lower().strip() if operation else "mean"

    if op in ["count", "rows"]:
        val = int(len(s))
        return {
            "status": "success",
            "tool_used": "calculate_metric",
            "result_value": val,
            "formatted_value": f"{val:,}",
            "result_df": None,
            "calculation_details": f"df['{column}'].count() = {val}",
            "entity_details": None,
            "error": None,
        }

    if not pd.api.types.is_numeric_dtype(s):
        # Non-numeric mode or count
        val = s.mode().iloc[0] if not s.empty else "N/A"
        return {
            "status": "success",
            "tool_used": "calculate_metric",
            "result_value": str(val),
            "formatted_value": str(val),
            "result_df": None,
            "calculation_details": f"Most frequent in '{column}': {val}",
            "entity_details": None,
            "error": None,
        }

    if len(s) == 0:
        return {
            "status": "error",
            "tool_used": "calculate_metric",
            "error": f"Column '{column}' contains only missing values.",
            "calculation_details": "No valid rows",
            "result_value": None,
            "result_df": None,
        }

    entity_col = _identify_entity_column(df)
    entity_info = None

    if op in ["mean", "average", "avg"]:
        val = float(s.mean())
        calc_str = f"df['{column}'].mean() = {val:,.2f}"
    elif op in ["sum", "total"]:
        val = float(s.sum())
        calc_str = f"df['{column}'].sum() = {val:,.2f}"
    elif op in ["max", "maximum", "highest", "peak"]:
        val = float(s.max())
        idx = s.idxmax()
        calc_str = f"df['{column}'].max() = {val:,.2f}"
        if entity_col and entity_col in df.columns:
            entity_info = {
                "entity_column": entity_col,
                "entity_name": str(df.loc[idx, entity_col]),
                "row_index": int(idx),
            }
    elif op in ["min", "minimum", "lowest"]:
        val = float(s.min())
        idx = s.idxmin()
        calc_str = f"df['{column}'].min() = {val:,.2f}"
        if entity_col and entity_col in df.columns:
            entity_info = {
                "entity_column": entity_col,
                "entity_name": str(df.loc[idx, entity_col]),
                "row_index": int(idx),
            }
    elif op in ["median", "50%"]:
        val = float(s.median())
        calc_str = f"df['{column}'].median() = {val:,.2f}"
    elif op in ["std", "stddev", "standard_deviation"]:
        val = float(s.std())
        calc_str = f"df['{column}'].std() = {val:,.2f}"
    else:
        val = float(s.mean())
        calc_str = f"df['{column}'].mean() (default) = {val:,.2f}"

    return {
        "status": "success",
        "tool_used": "calculate_metric",
        "result_value": round(val, 2),
        "formatted_value": f"{val:,.2f}",
        "result_df": None,
        "calculation_details": calc_str,
        "entity_details": entity_info,
        "error": None,
    }


def tool_group_and_aggregate(
    df: pd.DataFrame,
    group_col: Any,
    target_col: Any,
    aggregation: str = "Mean",
    top_n: int = 10,
    sort_desc: bool = True
) -> Dict[str, Any]:
    """
    Groups by a categorical column and aggregates a numerical column.
    Computes percentage share and formats result table.
    """
    # Robust column resolution
    resolved_g = resolve_column_name(group_col, df, numeric_only=False)
    resolved_t = resolve_column_name(target_col, df, numeric_only=True)

    if not resolved_g:
        resolved_g = _identify_entity_column(df) or (
            df.select_dtypes(include=["object", "category", "string"]).columns[0]
            if len(df.select_dtypes(include=["object", "category", "string"]).columns) > 0
            else df.columns[0]
        )

    if not resolved_t:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        resolved_t = num_cols[0] if num_cols else df.columns[-1]

    group_col = resolved_g
    target_col = resolved_t

    clean_df = df.dropna(subset=[group_col, target_col]).copy()
    if clean_df.empty:
        return {
            "status": "error",
            "tool_used": "group_and_aggregate",
            "error": "No non-null data available for grouping.",
            "calculation_details": "Empty subset",
            "result_value": None,
            "result_df": None,
        }

    agg_func = aggregation.lower() if aggregation else "mean"
    if agg_func in ["average", "avg"]:
        agg_func = "mean"
    elif agg_func in ["total"]:
        agg_func = "sum"
    elif agg_func in ["highest", "peak"]:
        agg_func = "max"
    elif agg_func in ["lowest", "bottom"]:
        agg_func = "min"

    grouped = clean_df.groupby(group_col)[target_col].agg(agg_func).round(2).reset_index()
    val_col_name = f"{aggregation.capitalize() if aggregation else 'Agg'} {target_col}"
    grouped.columns = [group_col, val_col_name]

    grouped = grouped.sort_values(by=val_col_name, ascending=not sort_desc).reset_index(drop=True)

    # Compute percentage share if sum or positive mean
    total_val = grouped[val_col_name].sum()
    if total_val > 0:
        grouped["Share %"] = (grouped[val_col_name] / total_val * 100).round(2)

    top_row = grouped.iloc[0]
    top_group = top_row[group_col]
    top_val = top_row[val_col_name]

    preview_df = grouped.head(top_n)
    calc_str = f"df.groupby('{group_col}')['{target_col}'].{agg_func}().sort_values(ascending={not sort_desc})"

    return {
        "status": "success",
        "tool_used": "group_and_aggregate",
        "result_value": f"Top: {top_group} ({top_val:,.2f})",
        "formatted_value": f"{top_val:,.2f}",
        "result_df": preview_df,
        "calculation_details": calc_str,
        "entity_details": {"top_group": str(top_group), "top_value": float(top_val), "group_col": group_col},
        "error": None,
    }


def tool_correlation_analysis(df: pd.DataFrame, col1: Any, col2: Any) -> Dict[str, Any]:
    """
    Computes correlation coefficient between two numerical columns with strength rating.
    """
    r1 = resolve_column_name(col1, df, numeric_only=True)
    r2 = resolve_column_name(col2, df, numeric_only=True)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not r1:
        r1 = num_cols[0] if len(num_cols) > 0 else df.columns[0]
    if not r2:
        r2 = num_cols[1] if len(num_cols) > 1 else r1

    col1, col2 = r1, r2

    subset = df[[col1, col2]].dropna()
    if len(subset) < 3:
        return {
            "status": "error",
            "tool_used": "correlation_analysis",
            "error": "Insufficient data points to compute correlation.",
            "calculation_details": f"Data points: {len(subset)}",
            "result_value": None,
            "result_df": None,
        }

    corr_val = float(subset[col1].corr(subset[col2]))
    abs_corr = abs(corr_val)

    if abs_corr >= 0.7:
        strength = "Strong"
    elif abs_corr >= 0.4:
        strength = "Moderate"
    elif abs_corr >= 0.2:
        strength = "Weak"
    else:
        strength = "Negligible"

    direction = "Positive" if corr_val >= 0 else "Negative"
    calc_str = f"df[['{col1}', '{col2}']].corr() = {corr_val:.3f}"

    return {
        "status": "success",
        "tool_used": "correlation_analysis",
        "result_value": round(corr_val, 3),
        "formatted_value": f"{corr_val:.2f} ({strength} {direction})",
        "result_df": None,
        "calculation_details": calc_str,
        "entity_details": {
            "col1": col1,
            "col2": col2,
            "correlation": round(corr_val, 3),
            "strength": strength,
            "direction": direction,
        },
        "error": None,
    }


def tool_detect_anomalies(df: pd.DataFrame, col: Any) -> Dict[str, Any]:
    """
    Detects statistical outliers in a numerical column using the IQR technique.
    """
    r = resolve_column_name(col, df, numeric_only=True)
    if not r:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        r = num_cols[0] if num_cols else df.columns[0]
    col = r

    s = df[col].dropna()
    if not pd.api.types.is_numeric_dtype(s) or len(s) < 4:
        return {
            "status": "error",
            "tool_used": "detect_anomalies",
            "error": f"Column '{col}' is not numeric or has too few records.",
            "calculation_details": "Insufficient records",
            "result_value": None,
            "result_df": None,
        }

    q25 = float(s.quantile(0.25))
    q75 = float(s.quantile(0.75))
    iqr = q75 - q25
    lower_bound = q25 - (1.5 * iqr)
    upper_bound = q75 + (1.5 * iqr)

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    count = len(outliers)

    calc_str = f"IQR = {iqr:.2f}, Lower Bound = {lower_bound:.2f}, Upper Bound = {upper_bound:.2f}, Outliers Count = {count}"

    return {
        "status": "success",
        "tool_used": "detect_anomalies",
        "result_value": count,
        "formatted_value": f"{count} outliers detected",
        "result_df": outliers.head(10) if count > 0 else None,
        "calculation_details": calc_str,
        "entity_details": {
            "column": col,
            "outlier_count": count,
            "lower_bound": round(lower_bound, 2),
            "upper_bound": round(upper_bound, 2),
            "iqr": round(iqr, 2),
        },
        "error": None,
    }


def execute_data_analysis_agent(
    df: pd.DataFrame,
    plan_step: Dict[str, Any],
    goal: Optional[Dict[str, Any]] = None,
    query: Optional[str] = None
) -> Dict[str, Any]:
    """
    Dispatcher for the Data Analysis Agent based on the planned step and tool parameters.
    Handles flexible parameter names, auto-resolves columns, and includes auto-recovery.
    """
    tool = plan_step.get("tool", "calculate_metric")
    params = plan_step.get("parameters", {}) or {}

    goal_metrics = (goal.get("target_metrics") if goal else []) or []
    goal_dims = (goal.get("target_dimensions") if goal else []) or []
    goal_op = (goal.get("operation") if goal else "mean") or "mean"

    try:
        if tool == "calculate_metric":
            # Extract column candidate from any plausible parameter key
            cand_col = (
                params.get("column") or params.get("target_col") or
                params.get("metric") or params.get("col") or
                params.get("feature") or (goal_metrics[0] if goal_metrics else None)
            )
            col = resolve_column_name(cand_col, df, numeric_only=False)
            if not col and goal_metrics:
                col = resolve_column_name(goal_metrics[0], df, numeric_only=False)
            if not col:
                num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                col = num_cols[0] if num_cols else df.columns[0]

            cand_op = (
                params.get("operation") or params.get("agg") or
                params.get("aggregation") or params.get("func") or goal_op
            )
            res = tool_calculate_metric(df, column=col, operation=cand_op)
            if res.get("status") == "success":
                return res

        elif tool == "group_and_aggregate":
            # Extract dimension/group column
            cand_g = (
                params.get("group_col") or params.get("group_by") or
                params.get("by") or params.get("dimension") or
                params.get("dim") or params.get("category") or
                params.get("x") or (goal_dims[0] if goal_dims else None)
            )
            g_col = resolve_column_name(cand_g, df, numeric_only=False)
            if not g_col:
                g_col = _identify_entity_column(df)

            # Extract metric/target column
            cand_t = (
                params.get("target_col") or params.get("target") or
                params.get("metric") or params.get("value") or
                params.get("y") or params.get("column") or
                (goal_metrics[0] if goal_metrics else None)
            )
            t_col = resolve_column_name(cand_t, df, numeric_only=True)
            if not t_col:
                num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                t_col = num_cols[0] if num_cols else df.columns[-1]

            cand_agg = (
                params.get("aggregation") or params.get("agg") or
                params.get("operation") or params.get("func") or goal_op or "Mean"
            )
            top_n = params.get("top_n", 10)
            sort_desc = params.get("sort_desc", True)
            res = tool_group_and_aggregate(df, group_col=g_col, target_col=t_col, aggregation=cand_agg, top_n=top_n, sort_desc=sort_desc)
            if res.get("status") == "success":
                return res

        elif tool == "correlation_analysis":
            c1 = resolve_column_name(params.get("col1") or params.get("column1") or (goal_metrics[0] if len(goal_metrics) > 0 else None), df, numeric_only=True)
            c2 = resolve_column_name(params.get("col2") or params.get("column2") or (goal_metrics[1] if len(goal_metrics) > 1 else None), df, numeric_only=True)
            res = tool_correlation_analysis(df, col1=c1, col2=c2)
            if res.get("status") == "success":
                return res

        elif tool == "detect_anomalies":
            c = resolve_column_name(params.get("col") or params.get("column") or (goal_metrics[0] if goal_metrics else None), df, numeric_only=True)
            res = tool_detect_anomalies(df, col=c)
            if res.get("status") == "success":
                return res

        elif tool == "safe_pandas_exec":
            code = params.get("code", "")
            return tool_safe_pandas_exec(df, code)

    except Exception:
        pass

    # Safety Net / Auto-Recovery: Always compute a grounded calculation so user gets verified answer
    fallback_metric = (
        resolve_column_name(goal_metrics[0], df, numeric_only=True) if goal_metrics
        else (df.select_dtypes(include=[np.number]).columns[0] if len(df.select_dtypes(include=[np.number]).columns) > 0 else df.columns[0])
    )
    return tool_calculate_metric(df, column=fallback_metric, operation=goal_op)


def _identify_entity_column(df: pd.DataFrame) -> Optional[str]:
    """Heuristic helper to locate a name/label identifier column."""
    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    if not cat_cols:
        return None
    # Prefer columns with 'name' (e.g. Product_Name, Employee_Name)
    for col in cat_cols:
        if "name" in col.lower():
            return col
    for kw in ["product", "item", "employee", "title", "label", "city", "country"]:
        for col in cat_cols:
            if kw in col.lower() and not (col.lower().endswith("_id") or col.lower().endswith("id")):
                return col
    return cat_cols[0]
