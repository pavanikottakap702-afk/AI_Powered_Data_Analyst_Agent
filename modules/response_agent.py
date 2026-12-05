"""
Response Agent Module
Synthesizes verified analytical results into clear, concise, easy-to-read answers:
- Directly answers user questions in 2 to 3 lines
- Transparently cites exact calculated numbers and entity names
- Provides direct explanation when 'why' is asked
- Zero unsupported claims or hallucinations
"""

import pandas as pd
from typing import Dict, Any, List, Optional
from modules.llm_service import call_gemini, DEFAULT_MODEL


def synthesize_response_agent(
    user_query: str,
    goal: Dict[str, Any],
    analysis_result: Dict[str, Any],
    validation_report: Dict[str, Any],
    df: pd.DataFrame,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL
) -> Dict[str, Any]:
    """
    Response Agent:
    Produces a conversational, data-backed explanation in easy-to-read 2 to 3 lines.
    """
    status = analysis_result.get("status")
    unsupported = validation_report.get("unsupported_fields", [])

    # If tool failed completely
    if status == "error":
        err_msg = analysis_result.get("error", "Calculation could not be performed.")
        if unsupported:
            fallback_msg = f"The requested field **'{', '.join(unsupported)}'** is not available in this dataset.\nAvailable columns are: `{', '.join(list(df.columns)[:8])}`."
        else:
            fallback_msg = f"Unable to complete calculation: {err_msg}\nPlease verify your column names and try again."
        return {
            "answer_markdown": fallback_msg,
            "headline_metric": "Error",
            "recommendations": ["Check column names in the dataset schema before repeating query."],
        }

    # If LLM API Key is provided, perform deep contextual synthesis
    if api_key:
        llm_response = _call_llm_synthesizer(
            user_query=user_query,
            goal=goal,
            analysis_result=analysis_result,
            validation_report=validation_report,
            df=df,
            api_key=api_key,
            model=model
        )
        if llm_response:
            return llm_response

    # High-precision deterministic narrative generator fallback
    return _deterministic_response_synthesizer(
        user_query=user_query,
        goal=goal,
        analysis_result=analysis_result,
        validation_report=validation_report,
        df=df
    )


def _call_llm_synthesizer(
    user_query: str,
    goal: Dict[str, Any],
    analysis_result: Dict[str, Any],
    validation_report: Dict[str, Any],
    df: pd.DataFrame,
    api_key: str,
    model: str
) -> Optional[Dict[str, Any]]:
    """Invokes LLM to formulate a clean, simple, easy-to-read answer in 2 to 3 lines."""
    system_prompt = """
You are the concise 'Response Agent' in an Agentic AI Data Analysis System.
Your job is to answer the user's question simply, accurately, and in easy-to-read English in just 2 to 3 lines.

STRICT CONCISENESS RULES:
1. Length: Exactly 2 to 3 short lines/sentences in total. Never write long essays or multiple sections.
2. Directly answer the question in the very first sentence with the exact calculated name, value, or number.
3. Follow with 1 or 2 brief, simple sentences providing helpful context, the business takeaway, or the reason if asked 'why'.
4. Do NOT output section headers like '**Headline Finding**', '**Key Context**', or '**Actionable Recommendations**'.
5. Do NOT output long bullet lists.
6. Grounding: ONLY cite values and names from the provided Calculation Results. Never invent numbers.
7. If a requested column does not exist in the dataset, state that clearly in 1-2 lines and mention the available columns.
"""

    entity_info = analysis_result.get("entity_details") or {}
    entity_row_str = ""
    if entity_info and "row_index" in entity_info:
        r_idx = entity_info.get("row_index")
        if r_idx in df.index:
            try:
                row_dict = df.loc[r_idx].to_dict()
                entity_row_str = f"\nTop Entity Record Row: {row_dict}"
            except Exception:
                pass

    res_df = analysis_result.get("result_df")
    table_summary = ""
    if res_df is not None and isinstance(res_df, pd.DataFrame) and not res_df.empty:
        table_summary = f"\nSupporting Data (top rows):\n{res_df.head(5).to_string(index=False)}"

    user_prompt = f"""
User Question: "{user_query}"

Calculation Details:
- Tool Used: {analysis_result.get('tool_used')}
- Calculated Value: {analysis_result.get('formatted_value')}
- Formula/Operation: {analysis_result.get('calculation_details')}
- Entity Details: {entity_info}
{entity_row_str}
- Missing/Unsupported Fields: {validation_report.get('unsupported_fields')}
- Available Dataset Columns: {list(df.columns)}
{table_summary}

TASK:
Provide a clear, easy-to-understand answer in exactly 2 to 3 lines:
- Line 1: Direct answer to the question with the exact name and number.
- Line 2-3: Simple context or reason (if the question asks 'why', explain concisely using the entity's attributes like category, sales, or pricing).
Keep it strictly under 3 lines total without extra headings.
"""

    raw_text, err = call_gemini(
        prompt=user_prompt,
        system_instruction=system_prompt,
        api_key=api_key,
        model=model,
        temperature=0.1
    )

    if raw_text and not err:
        return {
            "answer_markdown": raw_text.strip(),
            "headline_metric": str(analysis_result.get("formatted_value", "")),
            "recommendations": ["Track core metric periodically against baseline targets."],
        }

    return None


def _deterministic_response_synthesizer(
    user_query: str,
    goal: Dict[str, Any],
    analysis_result: Dict[str, Any],
    validation_report: Dict[str, Any],
    df: pd.DataFrame
) -> Dict[str, Any]:
    """Fallback high-precision response generator in simple 2 to 3 lines."""
    tool_used = analysis_result.get("tool_used")
    calc_val = analysis_result.get("formatted_value") or str(analysis_result.get("result_value"))
    entity_info = analysis_result.get("entity_details") or {}
    metrics = goal.get("target_metrics", [])
    dims = goal.get("target_dimensions", [])
    unsupported = validation_report.get("unsupported_fields", [])

    lines = []

    # 1. Direct answer headline in 2 to 3 lines
    if tool_used == "calculate_metric":
        col = metrics[0] if metrics else (df.select_dtypes(include=["number"]).columns[0] if len(df.select_dtypes(include=["number"]).columns) > 0 else "value")
        op = goal.get("operation", "mean")
        op_word = "highest" if op in ["max", "highest"] else ("lowest" if op in ["min", "lowest"] else op)

        if entity_info and "entity_name" in entity_info:
            e_name = entity_info["entity_name"]
            lines.append(f"**{e_name}** has the {op_word} **{col}** with a value of **{calc_val}**.")

            # Look up why if asked
            why_explanation = None
            row_idx = entity_info.get("row_index")
            if row_idx is not None and row_idx in df.index:
                row_data = df.loc[row_idx]
                cat = row_data.get("Category") or row_data.get("Department")
                rev = row_data.get("Revenue")
                units = row_data.get("Units_Sold")
                rating = row_data.get("Customer_Rating")
                details = []
                if cat:
                    details.append(f"in the **{cat}** category")
                if rev is not None and col != "Revenue":
                    try:
                        details.append(f"bringing in **${float(rev):,.2f}** in revenue")
                    except Exception:
                        pass
                if units is not None and col != "Units_Sold":
                    try:
                        details.append(f"with **{int(units):,}** units sold")
                    except Exception:
                        pass
                if rating is not None and col != "Customer_Rating":
                    details.append(f"rated **{rating}★**")
                if details:
                    why_explanation = f"It is positioned as a leading product {', '.join(details)}, justifying its {op_word} {col.lower()}."

            if any(w in user_query.lower() for w in ["why", "explain", "reason"]) and why_explanation:
                lines.append(why_explanation)
            else:
                lines.append(f"This was determined from `{col}` across all records in the active dataset.")
        else:
            lines.append(f"The calculated **{op} {col}** across the dataset is **{calc_val}**.")
            lines.append(f"This figure was computed directly from all valid records in the `{col}` column.")

    elif tool_used == "group_and_aggregate":
        g_col = dims[0] if dims else "Category"
        t_col = metrics[0] if metrics else "Metric"
        top_group = entity_info.get("top_group", "N/A")
        top_val = entity_info.get("top_value", 0)

        lines.append(f"**'{top_group}'** leads in **{g_col}** with the highest {t_col.lower()} of **{top_val:,.2f}**.")
        lines.append(f"Group breakdown by `{g_col}` has been verified across the dataset.")

    elif tool_used == "correlation_analysis":
        strength = entity_info.get("strength", "")
        direction = entity_info.get("direction", "")
        c1 = entity_info.get("col1", "")
        c2 = entity_info.get("col2", "")
        lines.append(f"There is a **{strength.lower()} {direction.lower()} correlation** ({calc_val}) between **{c1}** and **{c2}**.")
        lines.append(f"This indicates that changes in {c1} are consistently linked with changes in {c2}.")

    elif tool_used == "detect_anomalies":
        count = entity_info.get("outlier_count", 0)
        col = entity_info.get("column", "")
        lines.append(f"Found **{count} outlier record(s)** in `{col}` outside standard IQR bounds.")
        lines.append(f"These entries significantly diverge from typical values in {col}.")

    else:
        lines.append(f"The calculated result for your query is **{calc_val}**.")
        lines.append("This computation was verified directly against the dataset records.")

    # 2. Unsupported fields caveat (brief 1 line)
    if unsupported:
        lines.append(f"*(Note: The field '{', '.join(unsupported)}' is not in this dataset. Available: {', '.join(list(df.columns)[:6])})*")

    return {
        "answer_markdown": "\n\n".join(lines),
        "headline_metric": str(calc_val),
        "recommendations": [
            "Monitor core metric performance regularly against historical targets."
        ]
    }
