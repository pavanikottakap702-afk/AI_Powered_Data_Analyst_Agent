"""
Agent Orchestrator Module
Coordinates the multi-agent workflow:
[Goal Understanding Agent] -> [Planning Agent] -> [Data Analysis Agent]
    -> [Visualization Agent] -> [Validation Agent] -> [Response Agent]
Provides complete execution trace, timing, and error resilience.
"""

import time
import pandas as pd
from typing import Dict, Any, List, Optional
from modules.llm_service import DEFAULT_MODEL, get_resolved_api_key
from modules.agent_planner import understand_goal_agent, create_execution_plan_agent
from modules.data_analysis_agent import execute_data_analysis_agent
from modules.visualization_agent import generate_visualization_agent
from modules.validation_agent import validate_analysis_agent
from modules.response_agent import synthesize_response_agent


def run_agentic_analysis(
    query: str,
    df: pd.DataFrame,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    palette: str = "Cyber Violet"
) -> Dict[str, Any]:
    """
    Master pipeline executing the full Agentic AI Data Analysis workflow.
    Returns:
    - answer: Formatted markdown narrative response
    - data: Supporting DataFrame (if any)
    - figure: Plotly Figure (if visual generated)
    - goal: Understood goal dictionary
    - plan: Step-by-step execution plan
    - tools_used: List of tools called
    - validation: Validation report
    - execution_trace: List of chronological execution steps with details
    - is_llm_powered: Boolean indicating whether LLM was active
    """
    start_time = time.time()
    resolved_key = get_resolved_api_key(api_key)
    is_llm_active = bool(resolved_key)

    trace = []

    # -------------------------------------------------------------
    # Step 1: Goal Understanding Agent
    # -------------------------------------------------------------
    trace.append({
        "agent": "Goal Understanding Agent",
        "action": "Interpreting natural language question and mapping to dataset schema",
        "timestamp": round(time.time() - start_time, 2),
    })
    goal = understand_goal_agent(
        query=query,
        df=df,
        conversation_history=conversation_history,
        api_key=resolved_key,
        model=model
    )
    trace[-1]["details"] = {
        "objective": goal.get("objective"),
        "intent": goal.get("intent"),
        "metrics": goal.get("target_metrics"),
        "dimensions": goal.get("target_dimensions"),
        "missing_fields": goal.get("missing_columns")
    }

    # -------------------------------------------------------------
    # Step 2: Planning Agent
    # -------------------------------------------------------------
    trace.append({
        "agent": "Planning Agent",
        "action": "Decomposing analytical goal into structured execution steps",
        "timestamp": round(time.time() - start_time, 2),
    })
    plan = create_execution_plan_agent(
        goal=goal,
        df=df,
        api_key=resolved_key,
        model=model
    )
    trace[-1]["details"] = {
        "plan_title": plan.get("plan_title"),
        "total_steps": len(plan.get("steps", []))
    }

    # -------------------------------------------------------------
    # Step 3: Data Analysis Agent (Tool Execution)
    # -------------------------------------------------------------
    analysis_step = next((s for s in plan.get("steps", []) if s.get("agent") == "Data Analysis Agent"), None)
    if not analysis_step:
        analysis_step = {"tool": "calculate_metric", "parameters": {"column": df.columns[0], "operation": "count"}}

    trace.append({
        "agent": "Data Analysis Agent",
        "action": f"Executing tool '{analysis_step.get('tool')}' with verified Pandas calculations",
        "timestamp": round(time.time() - start_time, 2),
    })
    analysis_result = execute_data_analysis_agent(df=df, plan_step=analysis_step, goal=goal, query=query)
    trace[-1]["details"] = {
        "tool_used": analysis_result.get("tool_used"),
        "calculation": analysis_result.get("calculation_details"),
        "result_value": analysis_result.get("formatted_value") or str(analysis_result.get("result_value")),
        "status": analysis_result.get("status")
    }

    # -------------------------------------------------------------
    # Step 4: Visualization Agent
    # -------------------------------------------------------------
    trace.append({
        "agent": "Visualization Agent",
        "action": "Evaluating visual requirements and generating Plotly chart",
        "timestamp": round(time.time() - start_time, 2),
    })
    viz_result = generate_visualization_agent(
        df=df,
        goal=goal,
        analysis_result=analysis_result,
        palette=palette
    )
    fig = viz_result.get("figure")
    trace[-1]["details"] = {
        "chart_type": viz_result.get("chart_type"),
        "description": viz_result.get("description")
    }

    # -------------------------------------------------------------
    # Step 5: Validation Agent
    # -------------------------------------------------------------
    trace.append({
        "agent": "Validation Agent",
        "action": "Verifying calculation accuracy, column grounding, and anti-hallucination rules",
        "timestamp": round(time.time() - start_time, 2),
    })
    validation_report = validate_analysis_agent(
        df=df,
        goal=goal,
        analysis_result=analysis_result,
        user_query=query
    )
    trace[-1]["details"] = {
        "is_valid": validation_report.get("is_valid"),
        "checks_passed_count": len(validation_report.get("checks_passed", [])),
        "warnings": validation_report.get("warnings"),
        "audit_note": validation_report.get("audit_note")
    }

    # -------------------------------------------------------------
    # Step 6: Response Agent
    # -------------------------------------------------------------
    trace.append({
        "agent": "Response Agent",
        "action": "Synthesizing executive-ready findings and actionable recommendations",
        "timestamp": round(time.time() - start_time, 2),
    })
    response_pack = synthesize_response_agent(
        user_query=query,
        goal=goal,
        analysis_result=analysis_result,
        validation_report=validation_report,
        df=df,
        api_key=resolved_key,
        model=model
    )
    trace[-1]["details"] = {
        "headline_metric": response_pack.get("headline_metric"),
        "recommendations_count": len(response_pack.get("recommendations", []))
    }

    elapsed_time = round(time.time() - start_time, 2)

    return {
        "answer": response_pack.get("answer_markdown", ""),
        "headline_metric": response_pack.get("headline_metric"),
        "data": analysis_result.get("result_df"),
        "figure": fig,
        "goal": goal,
        "plan": plan,
        "analysis_result": analysis_result,
        "tools_used": [analysis_result.get("tool_used")],
        "validation": validation_report,
        "execution_trace": trace,
        "is_llm_powered": is_llm_active,
        "elapsed_seconds": elapsed_time
    }

