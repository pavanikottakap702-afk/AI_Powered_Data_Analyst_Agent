"""
Agent Planner Module
Implements:
1. Goal Understanding Agent: Interprets natural language queries, identifies user goals,
   detects requested metrics, dimensions, filters, and identifies missing or ambiguous fields.
2. Planning Agent: Decomposes the goal into an ordered sequence of executable analysis steps
   and selects the appropriate data tools.
"""

import json
import re
import difflib
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from modules.llm_service import call_gemini, parse_llm_json, DEFAULT_MODEL
from modules.data_analysis_agent import resolve_column_name, _identify_entity_column


def get_df_schema_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Generates a compact structural schema summary for LLM context."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
    date_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()

    sample_dict = {}
    for col in df.columns:
        valid_vals = df[col].dropna()
        if len(valid_vals) > 0:
            sample_dict[col] = valid_vals.iloc[:3].tolist()
        else:
            sample_dict[col] = []

    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "datetime_columns": date_cols,
        "samples_per_column": sample_dict,
    }


def understand_goal_agent(
    query: str,
    df: pd.DataFrame,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL
) -> Dict[str, Any]:
    """
    Goal Understanding Agent:
    Analyzes the user question, determines the exact intent, target columns,
    conditions, whether a chart is needed, and identifies if any requested columns are absent.
    """
    schema = get_df_schema_summary(df)
    columns_list = schema["columns"]

    system_prompt = """
You are the 'Goal Understanding Agent' in an Agentic AI Data Analysis System.
Your job is to strictly understand what the user wants to accomplish on the given dataset.
Rules:
1. Examine the available columns carefully. Do NOT hallucinate or assume columns that do not exist.
2. If the user refers to a concept (e.g. 'sales', 'profit', 'product', 'employee') match it to the real dataset columns or flag it in 'missing_columns' if absent.
3. Determine if the question implies a visualization (e.g., 'show graph', 'compare', 'trend', 'distribution', 'plot').
4. Return ONLY a valid JSON object matching the requested schema.
"""

    history_context = ""
    if conversation_history:
        recent = conversation_history[-3:]
        history_context = "\nRecent Conversation History:\n" + "\n".join([f"- {h.get('role', 'user')}: {h.get('content', '')}" for h in recent])

    user_prompt = f"""
Dataset Schema:
- Columns: {columns_list}
- Numerical Columns: {schema['numerical_columns']}
- Categorical Columns: {schema['categorical_columns']}
- Date/Time Columns: {schema['datetime_columns']}
- Sample values: {schema['samples_per_column']}
- Total Rows: {schema['total_rows']}
{history_context}

User Query: "{query}"

Analyze this query and return JSON:
{{
  "objective": "Clear 1-sentence description of the user's ultimate analytical goal",
  "intent": "One of: ['aggregation', 'group_by', 'comparison', 'trend', 'correlation', 'outlier_detection', 'filter', 'visualization', 'general_insights', 'unsupported']",
  "target_metrics": ["List of relevant numerical column names"],
  "target_dimensions": ["List of relevant categorical or date column names"],
  "operation": "One of: ['mean', 'sum', 'min', 'max', 'count', 'median', 'correlation', 'outliers', 'ranking', 'distribution', 'custom']",
  "filters": ["Any filter criteria identified, e.g. Region == 'North'"],
  "needs_chart": true or false,
  "suggested_chart_type": "One of: ['Bar Chart', 'Line Chart', 'Scatter Plot', 'Pie Chart', 'Histogram', 'Box Plot', 'Correlation Heatmap', 'None']",
  "missing_columns": ["Any metrics or columns requested by the user that DO NOT exist in the dataset"],
  "is_answerable": true or false
}}
"""

    if api_key:
        raw_resp, err = call_gemini(
            prompt=user_prompt,
            system_instruction=system_prompt,
            api_key=api_key,
            model=model,
            temperature=0.1,
            response_json=True
        )
        if raw_resp:
            parsed = parse_llm_json(raw_resp)
            if parsed and isinstance(parsed, dict) and "objective" in parsed:
                # Robustly resolve column references
                resolved_metrics = []
                for c in parsed.get("target_metrics", []):
                    r = resolve_column_name(c, df, numeric_only=True)
                    if r and r not in resolved_metrics:
                        resolved_metrics.append(r)

                resolved_dims = []
                for c in parsed.get("target_dimensions", []):
                    r = resolve_column_name(c, df, numeric_only=False)
                    if r and r not in resolved_dims:
                        resolved_dims.append(r)

                # Heuristic safety net if LLM failed to map column names
                heur = _heuristic_goal_understanding(query, df)
                if not resolved_metrics and heur.get("target_metrics"):
                    resolved_metrics = heur["target_metrics"]
                if not resolved_dims and heur.get("target_dimensions"):
                    resolved_dims = heur["target_dimensions"]
                if (not parsed.get("operation") or parsed.get("operation") in ["custom", ""]) and heur.get("operation") != "mean":
                    parsed["operation"] = heur["operation"]

                parsed["target_metrics"] = resolved_metrics
                parsed["target_dimensions"] = resolved_dims
                return parsed

    # Deterministic Heuristic Fallback for Goal Understanding
    return _heuristic_goal_understanding(query, df)


def _heuristic_goal_understanding(query: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Fallback heuristic goal understanding when LLM is unavailable or offline."""
    q = query.lower()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()

    target_metrics = []
    target_dims = []

    # 1. Whole-word exact column match (longest column names first)
    for col in sorted(list(df.columns), key=lambda x: len(x), reverse=True):
        col_clean = col.lower().replace("_", " ")
        pat = r"\b" + re.escape(col.lower()) + r"\b|\b" + re.escape(col_clean) + r"\b"
        if re.search(pat, q):
            if col in num_cols and col not in target_metrics:
                target_metrics.append(col)
            elif col in cat_cols and col not in target_dims:
                target_dims.append(col)

    # 2. Check synonyms against query words
    from modules.data_analysis_agent import COLUMN_SYNONYMS
    for concept, syns in COLUMN_SYNONYMS.items():
        for syn in syns:
            if re.search(r"\b" + re.escape(syn) + r"\b", q):
                if concept in ["price", "revenue", "units", "rating", "discount", "salary", "age", "experience"]:
                    res = resolve_column_name(concept, df, numeric_only=True)
                    if res and res not in target_metrics:
                        target_metrics.append(res)
                else:
                    res = resolve_column_name(concept, df, numeric_only=False)
                    if res and res not in target_dims:
                        target_dims.append(res)
                break

    # Detect operation
    operation = "mean"
    if any(w in q for w in ["highest", "maximum", "max", "top", "peak", "most expensive", "best", "most"]):
        operation = "max"
    elif any(w in q for w in ["lowest", "minimum", "min", "bottom", "cheapest", "worst", "least"]):
        operation = "min"
    elif any(w in q for w in ["total", "sum", "cumulative", "overall"]):
        operation = "sum"
    elif any(w in q for w in ["how many", "count", "number of"]):
        operation = "count"
    elif any(w in q for w in ["median", "middle"]):
        operation = "median"
    elif any(w in q for w in ["correlat", "relationship", "relate"]):
        operation = "correlation"
    elif any(w in q for w in ["outlier", "anomaly", "unusual", "extreme"]):
        operation = "outliers"

    # Intent
    intent = "aggregation"
    if operation == "correlation":
        intent = "correlation"
    elif operation == "outliers":
        intent = "outlier_detection"
    else:
        entity_names = ["product_name", "name", "employee_name", "item_name"]
        has_non_entity_dim = target_dims and not any(target_dims[0].lower() == en for en in entity_names)

        if (any(w in q for w in ["by", "per", "across", "for each"]) or
            (has_non_entity_dim and any(w in q for w in ["which", "compare", "top", "breakdown", "highest", "lowest", "leader"]))
        ) and (target_dims or cat_cols):
            intent = "group_by"
        elif any(w in q for w in ["compare", "vs", "versus"]):
            intent = "comparison"
        elif any(w in q for w in ["insight", "recommend", "summary", "overview"]):
            intent = "general_insights"

    needs_chart = any(w in q for w in ["chart", "graph", "plot", "visualize", "show me", "bar", "line", "scatter", "histogram"])
    if intent in ["group_by", "comparison", "trend", "correlation"]:
        needs_chart = True

    chart_type = "None"
    if needs_chart:
        if intent == "correlation" or len(target_metrics) >= 2:
            chart_type = "Scatter Plot"
        elif intent in ["group_by", "comparison"]:
            chart_type = "Bar Chart"
        elif any(w in q for w in ["distribut", "spread"]):
            chart_type = "Histogram"
        else:
            chart_type = "Bar Chart"

    # Check for missing columns
    common_concepts = ["profit", "cost", "churn", "loss", "margin", "tax", "budget"]
    missing_cols = []
    for concept in common_concepts:
        if concept in q and not any(concept in c.lower() for c in df.columns):
            missing_cols.append(concept)

    return {
        "objective": f"Analyze {', '.join(target_metrics) if target_metrics else 'dataset metrics'} based on user question '{query}'",
        "intent": intent,
        "target_metrics": target_metrics if target_metrics else (num_cols[:1] if num_cols else []),
        "target_dimensions": target_dims if target_dims else (cat_cols[:1] if cat_cols else []),
        "operation": operation,
        "filters": [],
        "needs_chart": needs_chart,
        "suggested_chart_type": chart_type,
        "missing_columns": missing_cols,
        "is_answerable": len(missing_cols) == 0 or len(target_metrics) > 0
    }


def create_execution_plan_agent(
    goal: Dict[str, Any],
    df: pd.DataFrame,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL
) -> Dict[str, Any]:
    """
    Planning Agent:
    Takes the structured goal and formulates an ordered multi-step execution plan,
    selecting specific analysis tools and parameters.
    """
    intent = goal.get("intent", "aggregation")
    metrics = goal.get("target_metrics", [])
    dims = goal.get("target_dimensions", [])
    operation = goal.get("operation", "mean")
    suggested_chart = goal.get("suggested_chart_type", "Bar Chart")

    system_prompt = """
You are the 'Planning Agent' in an Agentic AI Data Analysis System.
Your responsibility is to take the goal identified by the Goal Understanding Agent and construct
a crisp, ordered step-by-step task execution plan.

TOOL PARAMETERS REFERENCE:
1. 'calculate_metric': For single-column aggregations or extremes.
   parameters: {"column": "<numerical_or_date_column>", "operation": "max|min|mean|sum|count|median"}
2. 'group_and_aggregate': For group-by operations (e.g. sales by category, salary by department).
   parameters: {"group_col": "<categorical_or_date_column>", "target_col": "<numerical_column>", "aggregation": "Mean|Sum|Max|Min|Count", "top_n": 10}
3. 'correlation_analysis': For calculating bivariate correlation coefficients between numerical metrics.
   parameters: {"col1": "<numerical_column_1>", "col2": "<numerical_column_2>"}
4. 'detect_anomalies': For statistical outlier detection using IQR.
   parameters: {"col": "<numerical_column>"}
5. 'safe_pandas_exec': For custom multi-step filtering, ranking, or ratio calculations.
   parameters: {"code": "<python_code_assigning_to_result>"}
6. 'generate_chart': For rendering interactive Plotly charts.
   parameters: {"chart_type": "<Bar Chart|Line Chart|Scatter Plot|Pie Chart|Histogram|Box Plot>"}
7. 'validate_results': For checking data consistency and grounding.
   parameters: {}
8. 'synthesize_response': For drafting the final concise answer.
   parameters: {}

Return ONLY a valid JSON object matching the requested schema.
"""

    prompt = f"""
Goal Understanding Input:
{json.dumps(goal, indent=2)}

Available Columns in Dataset:
{list(df.columns)}

Construct an execution plan JSON:
{{
  "plan_title": "Short title of the plan",
  "steps": [
    {{
      "step_number": 1,
      "agent": "Data Analysis Agent",
      "tool": "calculate_metric" (or "group_and_aggregate" or "correlation_analysis" or "detect_anomalies"),
      "action_description": "What this step does",
      "parameters": {{ "column": "{metrics[0] if metrics else df.columns[0]}", "operation": "{operation}" }}
    }},
    {{
      "step_number": 2,
      "agent": "Validation Agent",
      "tool": "validate_results",
      "action_description": "Verify calculation accuracy and grounding",
      "parameters": {{}}
    }},
    {{
      "step_number": 3,
      "agent": "Response Agent",
      "tool": "synthesize_response",
      "action_description": "Synthesize concise 2-3 line response with exact calculated values",
      "parameters": {{}}
    }}
  ]
}}
"""

    if api_key:
        raw_resp, _ = call_gemini(
            prompt=prompt,
            system_instruction=system_prompt,
            api_key=api_key,
            model=model,
            temperature=0.1,
            response_json=True
        )
        if raw_resp:
            parsed = parse_llm_json(raw_resp)
            if parsed and isinstance(parsed, dict) and "steps" in parsed:
                # Sanitize plan step parameters
                for step in parsed.get("steps", []):
                    tool_name = step.get("tool")
                    params = step.get("parameters", {}) or {}
                    if tool_name == "calculate_metric":
                        c = resolve_column_name(params.get("column") or params.get("target_col") or (metrics[0] if metrics else None), df)
                        params["column"] = c or (metrics[0] if metrics else df.columns[0])
                        params["operation"] = params.get("operation") or params.get("agg") or operation
                        step["parameters"] = params
                    elif tool_name == "group_and_aggregate":
                        g = resolve_column_name(params.get("group_col") or params.get("group_by") or (dims[0] if dims else None), df)
                        t = resolve_column_name(params.get("target_col") or params.get("metric") or (metrics[0] if metrics else None), df, numeric_only=True)
                        params["group_col"] = g or (dims[0] if dims else _identify_entity_column(df))
                        params["target_col"] = t or (metrics[0] if metrics else df.columns[-1])
                        params["aggregation"] = params.get("aggregation") or params.get("agg") or operation
                        step["parameters"] = params
                return parsed

    # Deterministic Plan Generator Fallback
    return _heuristic_execution_plan(goal, df)


def _heuristic_execution_plan(goal: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    """Generates a reliable deterministic plan based on the goal intent."""
    intent = goal.get("intent", "aggregation")
    metrics = goal.get("target_metrics", [])
    dims = goal.get("target_dimensions", [])
    operation = goal.get("operation", "mean")
    needs_chart = goal.get("needs_chart", False)
    suggested_chart = goal.get("suggested_chart_type", "Bar Chart")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()

    metric_col = metrics[0] if metrics else (num_cols[0] if num_cols else None)
    dim_col = dims[0] if dims else (cat_cols[0] if cat_cols else None)

    steps = []

    # Step 1: Analytical execution
    if intent in ["group_by", "comparison"] and dim_col and metric_col:
        steps.append({
            "step_number": 1,
            "agent": "Data Analysis Agent",
            "tool": "group_and_aggregate",
            "action_description": f"Group dataset by '{dim_col}' and calculate '{operation}' of '{metric_col}'.",
            "parameters": {
                "group_col": dim_col,
                "target_col": metric_col,
                "aggregation": operation.capitalize() if operation != "mean" else "Mean",
                "top_n": 10
            }
        })
    elif intent == "correlation" and len(metrics) >= 2:
        steps.append({
            "step_number": 1,
            "agent": "Data Analysis Agent",
            "tool": "correlation_analysis",
            "action_description": f"Compute correlation between '{metrics[0]}' and '{metrics[1]}'.",
            "parameters": {"col1": metrics[0], "col2": metrics[1]}
        })
    elif intent == "outlier_detection" and metric_col:
        steps.append({
            "step_number": 1,
            "agent": "Data Analysis Agent",
            "tool": "detect_anomalies",
            "action_description": f"Identify statistical outliers in '{metric_col}' using IQR method.",
            "parameters": {"col": metric_col}
        })
    elif metric_col:
        steps.append({
            "step_number": 1,
            "agent": "Data Analysis Agent",
            "tool": "calculate_metric",
            "action_description": f"Calculate {operation} for column '{metric_col}'.",
            "parameters": {"column": metric_col, "operation": operation}
        })
    else:
        steps.append({
            "step_number": 1,
            "agent": "Data Analysis Agent",
            "tool": "calculate_metric",
            "action_description": "Analyze dataset summary dimensions and counts.",
            "parameters": {"column": df.columns[0], "operation": "count"}
        })

    step_counter = 2

    # Step 2: Visualization if requested
    if needs_chart and suggested_chart != "None":
        steps.append({
            "step_number": step_counter,
            "agent": "Visualization Agent",
            "tool": "generate_chart",
            "action_description": f"Construct interactive {suggested_chart} to visually display the analysis.",
            "parameters": {
                "chart_type": suggested_chart,
                "x_col": dim_col or metric_col,
                "y_col": metric_col
            }
        })
        step_counter += 1

    # Step 3: Validation
    steps.append({
        "step_number": step_counter,
        "agent": "Validation Agent",
        "tool": "validate_results",
        "action_description": "Check numerical precision, verify dataset grounding, and inspect for null or empty values.",
        "parameters": {}
    })
    step_counter += 1

    # Step 4: Executive synthesis
    steps.append({
        "step_number": step_counter,
        "agent": "Response Agent",
        "tool": "synthesize_response",
        "action_description": "Format conversational narrative answer with key figures and actionable business recommendations.",
        "parameters": {}
    })

    return {
        "plan_title": f"Plan: {intent.replace('_', ' ').capitalize()} for '{goal.get('objective', 'Dataset Inquiry')}'",
        "steps": steps
    }
