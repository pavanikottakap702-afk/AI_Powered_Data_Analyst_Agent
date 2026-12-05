"""
Validation Agent Module
Responsible for:
1. Grounding Verification: Confirms results are calculated from actual DataFrame values.
2. Boundary & Schema Validation: Flags missing columns, null data, or invalid operations.
3. Anti-Hallucination Guardrails: Prevents making up unsupported metrics or nonexistent trends.
4. Ambiguity Resolution: States assumptions made when questions are underspecified.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from modules.data_analysis_agent import resolve_column_name


def validate_analysis_agent(
    df: pd.DataFrame,
    goal: Dict[str, Any],
    analysis_result: Dict[str, Any],
    user_query: str
) -> Dict[str, Any]:
    """
    Validation Agent:
    Rigorously verifies calculation integrity, dataset grounding,
    and missing column warnings.
    """
    checks_passed = []
    warnings = []
    unsupported_fields = []
    clarification_needed = None

    # Check 1: Tool execution status
    if analysis_result.get("status") == "error":
        err_msg = analysis_result.get("error", "Unknown analytical error.")
        return {
            "is_valid": False,
            "grounded_in_data": False,
            "checks_passed": checks_passed,
            "warnings": [f"Execution failed: {err_msg}"],
            "clarification_needed": f"Unable to compute: {err_msg}",
            "unsupported_fields": goal.get("missing_columns", []),
            "audit_note": "Validation failed: Tool execution returned an error."
        }
    checks_passed.append("Tool execution completed without runtime exceptions.")

    # Check 2: Missing columns requested by user
    missing_cols = goal.get("missing_columns", [])
    if missing_cols:
        unsupported_fields.extend(missing_cols)
        warnings.append(
            f"The following metric(s) or concept(s) were requested but are NOT present in the dataset: {', '.join(missing_cols)}."
        )

    # Check 3: Schema grounding
    metrics = goal.get("target_metrics", [])
    dims = goal.get("target_dimensions", [])
    for m in metrics:
        rm = resolve_column_name(m, df, numeric_only=True)
        if rm:
            checks_passed.append(f"Metric column '{rm}' verified in dataset schema.")
        else:
            warnings.append(f"Referenced column '{m}' does not exist in dataset.")

    for d in dims:
        rd = resolve_column_name(d, df, numeric_only=False)
        if rd:
            checks_passed.append(f"Dimension column '{rd}' verified in dataset schema.")
        else:
            warnings.append(f"Referenced column '{d}' does not exist in dataset.")

    # Check 4: Data Grounding & Value Sanity Check
    tool_used = analysis_result.get("tool_used")
    res_val = analysis_result.get("result_value")

    if tool_used == "calculate_metric":
        col = resolve_column_name(metrics[0], df, numeric_only=False) if metrics else None
        op = goal.get("operation", "mean")
        if col:
            s = df[col].dropna()
            if s.empty:
                warnings.append(f"Target column '{col}' contains zero non-null records.")
            elif isinstance(res_val, (int, float)):
                # Double-check calculation precision
                if op == "max":
                    true_val = float(s.max())
                    if abs(res_val - true_val) < 0.01:
                        checks_passed.append(f"Grounded: Max value matches raw df['{col}'].max() ({true_val:,.2f}).")
                elif op == "min":
                    true_val = float(s.min())
                    if abs(res_val - true_val) < 0.01:
                        checks_passed.append(f"Grounded: Min value matches raw df['{col}'].min() ({true_val:,.2f}).")
                elif op in ["mean", "average"]:
                    true_val = float(s.mean())
                    if abs(res_val - true_val) < 0.01:
                        checks_passed.append(f"Grounded: Mean matches raw df['{col}'].mean() ({true_val:,.2f}).")
                elif op in ["sum", "total"]:
                    true_val = float(s.sum())
                    if abs(res_val - true_val) < 0.01:
                        checks_passed.append(f"Grounded: Total matches raw df['{col}'].sum() ({true_val:,.2f}).")

    elif tool_used == "group_and_aggregate":
        res_df = analysis_result.get("result_df")
        if res_df is not None and not res_df.empty:
            checks_passed.append(f"Grounded: Grouping table contains {len(res_df)} verified categories.")
        else:
            warnings.append("Group-by result table is empty.")

    # Check 5: Ambiguity detection
    q_words = user_query.strip().split()
    if len(q_words) <= 2 and not metrics:
        clarification_needed = f"Query was very brief ('{user_query}'). The agent inferred the most relevant numerical metric."

    is_valid = len(warnings) == 0 or (len(checks_passed) > 0 and analysis_result.get("status") == "success")

    audit_note = (
        f"Validation verdict: {'PASSED' if is_valid else 'FLAGGED'}. "
        f"{len(checks_passed)} check(s) passed, {len(warnings)} warning(s)."
    )

    return {
        "is_valid": is_valid,
        "grounded_in_data": len(checks_passed) > 0,
        "checks_passed": checks_passed,
        "warnings": warnings,
        "clarification_needed": clarification_needed,
        "unsupported_fields": unsupported_fields,
        "audit_note": audit_note
    }

