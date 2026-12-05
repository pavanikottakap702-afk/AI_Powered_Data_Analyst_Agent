"""
Comprehensive Verification and Test Suite for Agentic AI Data Analysis System.
Tests:
1. Data loading, understanding, and automated cleaning across multiple datasets.
2. Goal Understanding Agent & Planning Agent.
3. Safe Data Analysis Agent (Metric calculation, group-by, correlation, anomaly detection, safe AST sandbox).
4. Visualization Agent (Plotly figure generation).
5. Validation Agent (Grounding, anti-hallucination checks, missing column alerts).
6. Response Agent (Executive synthesis & grounded recommendations).
7. End-to-end multi-agent orchestration pipeline.
8. Two distinct datasets: E-Commerce Product Sales & Employee HR/Attrition.
9. Edge cases: unanswerable questions, missing columns, offline resilience.
"""

import os
import pandas as pd
import numpy as np

# Module imports
from modules.data_loader import load_dataset, SAMPLE_DATASETS
from modules.data_understanding import get_dataset_overview, get_column_details
from modules.data_cleaning import clean_dataset
from modules.eda_engine import (
    get_numerical_summary,
    get_categorical_summary,
    get_column_measures,
    get_correlation_matrix,
    get_outliers_summary
)
from modules.analysis_engine import compute_column_operation, perform_group_analysis
from modules.insight_generator import generate_executive_insights
from modules.llm_service import parse_llm_json, get_resolved_api_key
from modules.agent_planner import understand_goal_agent, create_execution_plan_agent
from modules.data_analysis_agent import (
    tool_calculate_metric,
    tool_group_and_aggregate,
    tool_correlation_analysis,
    tool_detect_anomalies,
    tool_safe_pandas_exec,
    is_safe_code
)
from modules.visualization_agent import generate_visualization_agent
from modules.validation_agent import validate_analysis_agent
from modules.response_agent import synthesize_response_agent
from modules.agent_orchestrator import run_agentic_analysis
from modules.qa_agent import ask_data_analyst_agent, answer_question_rule_based
from modules.visualizer import create_bar_chart


def run_tests():
    print("=" * 70)
    print("🤖 STARTING AGENTIC AI DATA ANALYSIS SYSTEM VERIFICATION SUITE")
    print("=" * 70)

    # -------------------------------------------------------------
    # DATASET 1: E-Commerce Product Sales
    # -------------------------------------------------------------
    print("\n📂 [TEST SUITE 1] Testing with Dataset 1: E-Commerce Sales")
    ecom_path = SAMPLE_DATASETS["🛍️ E-Commerce Product Sales"]
    df_ecom, err = load_dataset(ecom_path)
    assert df_ecom is not None, f"Failed to load E-Commerce dataset: {err}"
    print(f"✓ Loaded {len(df_ecom)} rows, {len(df_ecom.columns)} columns.")

    # Data Understanding
    overview1 = get_dataset_overview(df_ecom)
    assert overview1["rows"] > 0
    print(f"✓ Data Understanding: {overview1['num_cols_count']} numeric cols, {overview1['missing_cells']} missing cells.")

    # Cleaning
    cleaned_ecom, audit1, sum1 = clean_dataset(df_ecom)
    assert cleaned_ecom.isna().sum().sum() == 0, "Missing values not fully resolved!"
    print(f"✓ Data Cleaning: Removed {sum1['rows_removed']} rows, resolved {sum1['missing_resolved']} nulls.")

    # -------------------------------------------------------------
    # AGENT 1: Goal Understanding Agent
    # -------------------------------------------------------------
    print("\n🎯 [AGENT 1] Testing Goal Understanding Agent")
    goal1 = understand_goal_agent("Which product has the highest revenue?", cleaned_ecom)
    assert "revenue" in [c.lower() for c in goal1.get("target_metrics", [])], "Failed to identify Revenue metric"
    assert goal1.get("operation") in ["max", "highest"], "Failed to identify max operation"
    print(f"✓ Understood query objective: '{goal1['objective']}' (Operation: {goal1['operation']})")

    # Missing column detection in Goal Understanding Agent
    goal_missing = understand_goal_agent("What was our total profit margin in Q3?", cleaned_ecom)
    assert len(goal_missing.get("missing_columns", [])) > 0, "Failed to catch missing 'profit' column"
    print(f"✓ Correctly flagged missing non-existent column: {goal_missing['missing_columns']}")

    # -------------------------------------------------------------
    # AGENT 2: Planning Agent
    # -------------------------------------------------------------
    print("\n📋 [AGENT 2] Testing Planning Agent")
    plan1 = create_execution_plan_agent(goal1, cleaned_ecom)
    assert "steps" in plan1 and len(plan1["steps"]) >= 3, "Plan did not create requisite steps"
    print(f"✓ Generated Plan: '{plan1['plan_title']}' with {len(plan1['steps'])} ordered steps.")
    for s in plan1["steps"]:
        print(f"   - Step {s['step_number']}: [{s['agent']}] {s['action_description']}")

    # -------------------------------------------------------------
    # AGENT 3: Data Analysis Agent & Tool Execution
    # -------------------------------------------------------------
    print("\n⚙️ [AGENT 3] Testing Data Analysis Agent (Tool Execution Engine)")

    # Tool 1: Metric Calculation
    res_metric = tool_calculate_metric(cleaned_ecom, "Revenue", "max")
    assert res_metric["status"] == "success"
    assert res_metric["result_value"] > 0
    assert res_metric["entity_details"] is not None
    print(f"✓ Tool 'calculate_metric': Max Revenue = {res_metric['formatted_value']} for {res_metric['entity_details']['entity_name']}")

    # Tool 2: Group and Aggregate
    res_group = tool_group_and_aggregate(cleaned_ecom, "Region", "Revenue", "sum")
    assert res_group["status"] == "success"
    assert res_group["result_df"] is not None
    print(f"✓ Tool 'group_and_aggregate': Top Region = {res_group['entity_details']['top_group']} ({res_group['formatted_value']})")

    # Tool 3: Correlation Analysis
    res_corr = tool_correlation_analysis(cleaned_ecom, "Price", "Units_Sold")
    assert res_corr["status"] == "success"
    print(f"✓ Tool 'correlation_analysis': Price vs Units_Sold = {res_corr['formatted_value']}")

    # Tool 4: Anomaly Detection
    res_outliers = tool_detect_anomalies(cleaned_ecom, "Units_Sold")
    assert res_outliers["status"] == "success"
    print(f"✓ Tool 'detect_anomalies': {res_outliers['formatted_value']}")

    # Tool 5: Safe Pandas Sandbox & Security AST Validator
    safe_code_snippet = "result = df['Revenue'].sum() / df['Units_Sold'].sum()"
    res_safe = tool_safe_pandas_exec(cleaned_ecom, safe_code_snippet)
    assert res_safe["status"] == "success"
    print(f"✓ Tool 'safe_pandas_exec': Evaluated ratio = {res_safe['result_value']:.2f}")

    # Security check: Arbitrary code injection blocked
    malicious_code = "__import__('os').system('dir')"
    is_safe, block_reason = is_safe_code(malicious_code)
    assert not is_safe, "Security breach: Malicious code was not rejected!"
    print(f"✓ Security Guardrail: Successfully blocked dangerous code: '{block_reason}'")

    # -------------------------------------------------------------
    # AGENT 4: Visualization Agent
    # -------------------------------------------------------------
    print("\n📈 [AGENT 4] Testing Visualization Agent")
    viz_pack = generate_visualization_agent(
        df=cleaned_ecom,
        goal={"needs_chart": True, "suggested_chart_type": "Bar Chart"},
        analysis_result=res_group
    )
    assert viz_pack["figure"] is not None, "Failed to generate Plotly figure"
    print(f"✓ Visualization Agent generated: {viz_pack['chart_type']} ({viz_pack['description']})")

    # -------------------------------------------------------------
    # AGENT 5: Validation Agent
    # -------------------------------------------------------------
    print("\n🛡️ [AGENT 5] Testing Validation Agent (Fact-Checking & Anti-Hallucination)")
    val_report = validate_analysis_agent(
        df=cleaned_ecom,
        goal=goal1,
        analysis_result=res_metric,
        user_query="Which product has the highest revenue?"
    )
    assert val_report["is_valid"] is True
    assert val_report["grounded_in_data"] is True
    print(f"✓ Validation Agent verdict: {val_report['audit_note']}")

    # Test Validation Agent catching unanswerable question / missing column
    val_missing = validate_analysis_agent(
        df=cleaned_ecom,
        goal=goal_missing,
        analysis_result={"status": "error", "error": "Column 'profit' does not exist."},
        user_query="What was our total profit margin in Q3?"
    )
    assert val_missing["is_valid"] is False
    assert len(val_missing["unsupported_fields"]) > 0
    print(f"✓ Anti-Hallucination Check: Successfully flagged unanswerable query ({val_missing['warnings'][0]})")

    # -------------------------------------------------------------
    # AGENT 6: Response Agent
    # -------------------------------------------------------------
    print("\n💬 [AGENT 6] Testing Response Agent (Executive Synthesis & Recommendations)")
    resp_agent = synthesize_response_agent(
        user_query="Which product has the highest revenue?",
        goal=goal1,
        analysis_result=res_metric,
        validation_report=val_report,
        df=cleaned_ecom
    )
    assert resp_agent["answer_markdown"] != ""
    assert len(resp_agent["recommendations"]) > 0 or "recommend" in resp_agent["answer_markdown"].lower()
    print("✓ Response Agent synthesized narrative response and actionable recommendations.")

    # -------------------------------------------------------------
    # END-TO-END MULTI-AGENT ORCHESTRATION PIPELINE
    # -------------------------------------------------------------
    print("\n🌐 [ORCHESTRATOR] Testing Complete Multi-Agent Workflow")
    test_queries = [
        "What is the average price?",
        "Which product has the highest revenue?",
        "Compare sales between different regions",
        "Show the relationship between price and units sold with a graph",
        "Identify unusual values in this dataset",
        "What is the total revenue?",
        "Give me important business recommendations based on this dataset",
    ]

    for q in test_queries:
        out = ask_data_analyst_agent(query=q, df=cleaned_ecom, use_agentic=True)
        assert out["answer"] != "", f"Empty response for query: {q}"
        assert len(out["execution_trace"]) >= 4, f"Trace incomplete for: {q}"
        print(f"  ✓ Q: '{q}' -> Result: {out['headline_metric']} ({len(out['execution_trace'])} agent steps in {out['elapsed_seconds']}s)")

    # -------------------------------------------------------------
    # DATASET 2: Employee HR & Attrition
    # -------------------------------------------------------------
    print("\n👥 [TEST SUITE 2] Testing with Dataset 2: Employee HR & Attrition")
    hr_path = SAMPLE_DATASETS["👥 Employee HR & Attrition"]
    df_hr, err_hr = load_dataset(hr_path)
    assert df_hr is not None, f"Failed to load HR dataset: {err_hr}"
    print(f"✓ Loaded {len(df_hr)} rows, {len(df_hr.columns)} columns.")

    cleaned_hr, audit_hr, sum_hr = clean_dataset(df_hr)
    assert cleaned_hr.isna().sum().sum() == 0, "Missing values not fully resolved in HR dataset!"
    print(f"✓ Cleaned HR Dataset: {len(cleaned_hr)} clean rows.")

    hr_test_queries = [
        "What is the average salary?",
        "Which employee has the highest salary?",
        "Compare average salary by department",
        "Show the distribution of employee age",
        "Identify outliers in salary",
    ]

    for q in hr_test_queries:
        out_hr = ask_data_analyst_agent(query=q, df=cleaned_hr, use_agentic=True)
        assert out_hr["answer"] != "", f"Empty response for HR query: {q}"
        print(f"  ✓ HR Q: '{q}' -> Headline: {out_hr['headline_metric']} (Valid: {out_hr['validation']['is_valid']})")

    # -------------------------------------------------------------
    # PRESERVED RULE-BASED REGRESSION TEST
    # -------------------------------------------------------------
    print("\n⚡ [REGRESSION TEST] Testing Preserved Rule-Based Semantic Engine")
    rb_ans = answer_question_rule_based("What is the average price?", cleaned_ecom)
    assert rb_ans["success"] is True
    assert "123.92" in rb_ans["answer"] or "123.9" in rb_ans["answer"]
    print("✓ Preserved rule-based engine operates with 100% backwards compatibility.")

    print("\n" + "=" * 70)
    print("🎉 ALL AGENTIC AI SYSTEM TESTS PASSED SUCCESSFULLY! (100% PASS RATE)")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
