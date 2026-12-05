"""
AI Data Analyst QA Agent Module
Provides both:
1. Agentic AI Pipeline: Multi-agent LLM-powered data analysis workflow
   (Goal Understanding -> Planning -> Data Analysis -> Visualization -> Validation -> Response Agent)
2. Preserved Rule-Based Semantic Engine: Zero-setup deterministic fallback engine.
"""

import re
import difflib
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple, List

from modules.agent_orchestrator import run_agentic_analysis
from modules.llm_service import DEFAULT_MODEL, get_resolved_api_key


# Common column synonyms for semantic matching
COLUMN_SYNONYMS = {
    "price": ["price", "cost", "unit_price", "rate", "amount", "fee"],
    "revenue": ["revenue", "sales", "turnover", "total_sales", "income", "earnings"],
    "units": ["units", "units_sold", "quantity", "volume", "count", "items_sold"],
    "product": ["product", "product_name", "item", "title", "sku", "good"],
    "category": ["category", "type", "segment", "department", "group"],
    "rating": ["rating", "customer_rating", "score", "stars", "feedback"],
    "discount": ["discount", "discount_percent", "rebate", "markdown"],
    "salary": ["salary", "pay", "compensation", "wage", "annual_salary"],
    "employee": ["employee", "name", "staff", "person", "worker", "employee_name"],
    "department": ["department", "dept", "division", "team"],
    "age": ["age", "years_old"],
    "experience": ["experience", "experience_years", "tenure", "years"],
}

STOP_WORDS = {
    "what", "is", "the", "are", "there", "in", "of", "to", "a", "an", "for", "by", "per",
    "each", "and", "or", "which", "how", "many", "much", "show", "me", "tell", "give", "get",
    "calculate", "find", "has", "have", "with", "all", "records", "data", "dataset", "table",
    "highest", "lowest", "maximum", "minimum", "max", "min", "average", "avg", "mean",
    "total", "sum", "count"
}


def ask_data_analyst_agent(
    query: str,
    df: pd.DataFrame,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    use_agentic: bool = True,
    palette: str = "Cyber Violet"
) -> Dict[str, Any]:
    """
    Main entry point for asking questions to the AI Data Analyst.
    Dispatches to either the Agentic AI Multi-Agent Workflow or the Preserved Rule-Based Engine.
    """
    if use_agentic:
        return run_agentic_analysis(
            query=query,
            df=df,
            conversation_history=conversation_history,
            api_key=api_key,
            model=model,
            palette=palette
        )
    else:
        # Fallback to preserved rule-based engine
        rb_res = answer_question_rule_based(query, df)
        return {
            "answer": rb_res.get("answer", ""),
            "headline_metric": str(rb_res.get("value", "")),
            "data": rb_res.get("data"),
            "figure": None,
            "goal": {"objective": query, "intent": rb_res.get("type")},
            "plan": {"steps": [{"step_number": 1, "agent": "Rule-Based Engine", "action_description": rb_res.get("calculation")}]},
            "analysis_result": rb_res,
            "tools_used": [rb_res.get("type")],
            "validation": {"is_valid": rb_res.get("success", False), "warnings": []},
            "execution_trace": [
                {"agent": "Rule-Based Engine", "action": "Pattern-matching semantic query execution", "timestamp": 0.01}
            ],
            "is_llm_powered": False,
            "elapsed_seconds": 0.05
        }


# =============================================================================
# PRESERVED RULE-BASED SEMANTIC QUERY ENGINE (Original Working Implementation)
# =============================================================================

def _find_target_column(query: str, columns: List[str]) -> Optional[str]:
    """Finds intended column from query string using exact, synonym, token, and fuzzy match."""
    q_lower = query.lower()
    col_map = {c.lower(): c for c in columns}
    sorted_cols = sorted(columns, key=lambda c: len(c), reverse=True)

    # 1. Direct column name in query
    for col in sorted_cols:
        col_clean = col.lower().replace("_", " ")
        if col.lower() in q_lower or col_clean in q_lower:
            return col

    # 2. Check synonyms against query
    for canon, syns in COLUMN_SYNONYMS.items():
        for syn in syns:
            if re.search(r"\b" + re.escape(syn) + r"\b", q_lower):
                for col in sorted_cols:
                    if canon in col.lower() or any(s in col.lower() for s in syns):
                        return col

    # 3. Token-based matching excluding stopwords
    tokens = [re.sub(r"[^a-zA-Z0-9_]", "", w) for w in q_lower.split()]
    meaningful_tokens = [t for t in tokens if t and t not in STOP_WORDS and len(t) > 2]

    for t in meaningful_tokens:
        if t in col_map:
            return col_map[t]
        for col in sorted_cols:
            if t in col.lower().split("_") or t in col.lower():
                return col

    # 4. Fuzzy match on meaningful tokens
    for t in meaningful_tokens:
        matches = difflib.get_close_matches(t, [c.lower() for c in columns], n=1, cutoff=0.7)
        if matches:
            return col_map[matches[0]]

    return None


def _find_best_column_match(token: str, columns: List[str]) -> Optional[str]:
    return _find_target_column(token, columns)


def _find_entity_column(df: pd.DataFrame) -> Optional[str]:
    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    if not cat_cols:
        return None
    for kw in ["name", "product", "item", "employee", "title", "label", "city", "country"]:
        for col in cat_cols:
            if kw in col.lower():
                return col
    return cat_cols[0]


def answer_question_rule_based(query: str, df: pd.DataFrame) -> Dict[str, Any]:
    """
    Original preserved rule-based question-and-answer system.
    Parses natural language question using regex and semantic heuristics,
    performs Pandas operations, validates results, and formats a human response.
    """
    q = query.lower().strip()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    all_cols = list(df.columns)
    entity_col = _find_entity_column(df)

    # 1. Count question
    if re.search(r"how many\s+(products|items|employees|records|rows|orders|entries|are there)", q) or q in ["count", "total rows", "how many rows"]:
        row_count = len(df)
        noun = "records"
        for word in ["products", "employees", "orders", "customers", "items"]:
            if word in q:
                noun = word
                break
        return {
            "query": query,
            "type": "count",
            "answer": f"There are **{row_count:,}** {noun} in the dataset.",
            "value": row_count,
            "calculation": f"Calculated using `len(df)` = {row_count}",
            "column_used": "Entire Dataset",
            "success": True,
            "data": None
        }

    # 2. Group By / Breakdown
    group_match = re.search(r"(average|avg|mean|total|sum|count|max|min)?\s*(.*?)\s+(by|per|across|for each)\s+([a-zA-Z0-9_\s]+)", q)
    if group_match and cat_cols:
        agg_raw = group_match.group(1) or "mean"
        metric_candidate = group_match.group(2).strip()
        group_candidate = group_match.group(4).strip()

        matched_group_col = _find_target_column(group_candidate, cat_cols) or (cat_cols[0] if cat_cols else None)
        matched_num_col = _find_target_column(metric_candidate, num_cols) or (num_cols[0] if num_cols else None)

        if matched_group_col and matched_num_col:
            agg_type = "sum" if "total" in agg_raw or "sum" in agg_raw else "mean"
            agg_label = "Total" if agg_type == "sum" else "Average"

            res_df = df.groupby(matched_group_col)[matched_num_col].agg(agg_type).round(2).reset_index()
            res_df.columns = [matched_group_col, f"{agg_label} {matched_num_col}"]
            res_df = res_df.sort_values(by=f"{agg_label} {matched_num_col}", ascending=False).reset_index(drop=True)

            top_row = res_df.iloc[0]
            top_group = top_row[matched_group_col]
            top_val = top_row[f"{agg_label} {matched_num_col}"]

            answer_text = (
                f"Here is the breakdown of **{agg_label.lower()} {matched_num_col} by {matched_group_col}**. "
                f"**'{top_group}'** holds the highest value at **{top_val:,.2f}**."
            )

            return {
                "query": query,
                "type": "group_by",
                "answer": answer_text,
                "value": top_val,
                "calculation": f"Grouped by `{matched_group_col}` and aggregated `{matched_num_col}` using `{agg_type}()`",
                "column_used": f"{matched_group_col}, {matched_num_col}",
                "success": True,
                "data": res_df
            }

    # 3. Maximum
    if re.search(r"(highest|maximum|max|top|peak|most expensive|largest|greatest|best)", q):
        target_col = _find_target_column(q, num_cols) or (num_cols[0] if num_cols else None)
        if target_col:
            clean_s = df[target_col].dropna()
            if not clean_s.empty:
                max_idx = clean_s.idxmax()
                max_val = clean_s.loc[max_idx]
                if entity_col and entity_col in df.columns:
                    entity_name = str(df.loc[max_idx, entity_col])
                    answer_text = f"The {entity_col.replace('_', ' ').lower()} with the highest **{target_col}** is **{entity_name}** with a value of **{max_val:,.2f}**."
                else:
                    answer_text = f"The maximum value for **{target_col}** in the dataset is **{max_val:,.2f}**."

                return {
                    "query": query,
                    "type": "maximum",
                    "answer": answer_text,
                    "value": round(float(max_val), 2),
                    "calculation": f"`df['{target_col}'].max()` = {max_val:,.2f}",
                    "column_used": target_col,
                    "success": True,
                    "data": pd.DataFrame([df.loc[max_idx].to_dict()])
                }

    # 4. Minimum
    if re.search(r"(lowest|minimum|min|bottom|cheapest|least|smallest|worst)", q):
        target_col = _find_target_column(q, num_cols) or (num_cols[0] if num_cols else None)
        if target_col:
            clean_s = df[target_col].dropna()
            if not clean_s.empty:
                min_idx = clean_s.idxmin()
                min_val = clean_s.loc[min_idx]
                if entity_col and entity_col in df.columns:
                    entity_name = str(df.loc[min_idx, entity_col])
                    answer_text = f"The {entity_col.replace('_', ' ').lower()} with the lowest **{target_col}** is **{entity_name}** with a value of **{min_val:,.2f}**."
                else:
                    answer_text = f"The minimum value for **{target_col}** in the dataset is **{min_val:,.2f}**."

                return {
                    "query": query,
                    "type": "minimum",
                    "answer": answer_text,
                    "value": round(float(min_val), 2),
                    "calculation": f"`df['{target_col}'].min()` = {min_val:,.2f}",
                    "column_used": target_col,
                    "success": True,
                    "data": pd.DataFrame([df.loc[min_idx].to_dict()])
                }

    # 5. Average
    if re.search(r"(average|avg|mean|typical)", q):
        target_col = _find_target_column(q, num_cols) or (num_cols[0] if num_cols else None)
        if target_col:
            clean_s = df[target_col].dropna()
            if not clean_s.empty:
                avg_val = float(clean_s.mean())
                return {
                    "query": query,
                    "type": "average",
                    "answer": f"The average **{target_col}** across all records is **{avg_val:,.2f}**.",
                    "value": round(avg_val, 2),
                    "calculation": f"`df['{target_col}'].mean()` = {avg_val:,.2f} (from {len(clean_s)} valid records)",
                    "column_used": target_col,
                    "success": True,
                    "data": None
                }

    # 6. Total / Sum
    if re.search(r"(total|sum|overall|aggregate)", q):
        target_col = _find_target_column(q, num_cols) or (num_cols[0] if num_cols else None)
        if target_col:
            clean_s = df[target_col].dropna()
            if not clean_s.empty:
                sum_val = float(clean_s.sum())
                return {
                    "query": query,
                    "type": "total",
                    "answer": f"The total cumulative **{target_col}** is **{sum_val:,.2f}**.",
                    "value": round(sum_val, 2),
                    "calculation": f"`df['{target_col}'].sum()` = {sum_val:,.2f}",
                    "column_used": target_col,
                    "success": True,
                    "data": None
                }

    # 7. Correlation
    if re.search(r"(correlation|relationship|relate|depend|scatter)", q):
        matched_cols = []
        for word in q.split():
            clean_word = re.sub(r"[^a-zA-Z0-9_]", "", word)
            match = _find_best_column_match(clean_word, num_cols)
            if match and match not in matched_cols:
                matched_cols.append(match)

        if len(matched_cols) >= 2:
            c1, c2 = matched_cols[0], matched_cols[1]
            corr_val = float(df[[c1, c2]].dropna().corr().iloc[0, 1])
            strength = "strong" if abs(corr_val) >= 0.7 else "moderate" if abs(corr_val) >= 0.4 else "weak"
            direction = "positive" if corr_val > 0 else "negative"
            return {
                "query": query,
                "type": "correlation",
                "answer": f"The correlation between **{c1}** and **{c2}** is **{corr_val:.2f}** ({strength} {direction} correlation).",
                "value": round(corr_val, 3),
                "calculation": f"`df[['{c1}', '{c2}']].corr()` = {corr_val:.3f}",
                "column_used": f"{c1}, {c2}",
                "success": True,
                "data": None
            }

    # Fallback
    available_cols_str = ", ".join(all_cols)
    return {
        "query": query,
        "type": "unrecognized",
        "answer": (
            "I could not clearly determine the exact metric or calculation requested. "
            f"Available columns in this dataset are: **{available_cols_str}**.\n\n"
            "Try asking questions such as:\n"
            "- *'Which product has the highest price?'*\n"
            "- *'What is the average price?'*\n"
            "- *'What is the total revenue?'*\n"
            "- *'How many products are there?'*\n"
            "- *'Average sales by category'*"
        ),
        "value": None,
        "calculation": "None executed",
        "column_used": "N/A",
        "success": False,
        "data": None
    }
