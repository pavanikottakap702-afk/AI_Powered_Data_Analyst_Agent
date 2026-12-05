"""
AI-Powered Automated Data Analysis Agent
Upgraded with LLM-Powered Agentic AI Architecture (Google Gemini API)
Coordinates:
- Goal Understanding Agent
- Planning Agent
- Data Analysis Agent (Safe Tool Execution & Grounded Pandas Calculations)
- Visualization Agent (Plotly Figure Generation)
- Validation Agent (Fact Verification & Anti-Hallucination Guardrails)
- Response Agent (Executive Explanations & Actionable Business Recommendations)
"""

import os
import streamlit as st
import pandas as pd
import numpy as np

# Module imports
from modules.data_loader import load_dataset, get_excel_sheets, SAMPLE_DATASETS
from modules.data_understanding import get_dataset_overview, get_column_details
from modules.data_cleaning import clean_dataset, convert_df_to_csv, convert_df_to_excel
from modules.eda_engine import (
    get_numerical_summary,
    get_categorical_summary,
    get_column_measures,
    get_correlation_matrix,
    get_outliers_summary,
)
from modules.visualizer import (
    auto_recommend_chart_and_columns,
    create_bar_chart,
    create_line_chart,
    create_pie_chart,
    create_scatter_plot,
    create_histogram,
    create_box_plot,
    create_correlation_heatmap,
    COLOR_PALETTES,
)
from modules.analysis_engine import compute_column_operation, perform_group_analysis
from modules.insight_generator import generate_executive_insights
from modules.qa_agent import ask_data_analyst_agent, answer_question_rule_based
from modules.llm_service import (
    test_llm_connection,
    test_gemini_connection,
    SUPPORTED_PROVIDERS,
    PROVIDER_MODELS,
    PROVIDER_GROQ,
    PROVIDER_GEMINI,
    PROVIDER_OPENROUTER,
    PROVIDER_OFFLINE,
    DEFAULT_PROVIDER,
    DEFAULT_MODEL,
    get_resolved_api_key,
    auto_detect_provider,
    get_groq_available_models,
)


# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Agentic AI Data Analysis System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
if os.path.exists("style.css"):
    with open("style.css", "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None
if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = None
if "cleaning_audit_log" not in st.session_state:
    st.session_state.cleaning_audit_log = []
if "cleaning_summary" not in st.session_state:
    st.session_state.cleaning_summary = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ai_provider" not in st.session_state:
    st.session_state.ai_provider = PROVIDER_GROQ
if "gemini_api_key" not in st.session_state:
    st.session_state.gemini_api_key = get_resolved_api_key() or ""
if "selected_model" not in st.session_state:
    st.session_state.selected_model = DEFAULT_MODEL
if "analysis_mode" not in st.session_state:
    st.session_state.analysis_mode = "🤖 Full Agentic Multi-Agent"
if "reset_id" not in st.session_state:
    st.session_state.reset_id = 0


# -----------------------------------------------------------------------------
# Sidebar: AI Configuration & Dataset Ingestion
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🤖 Agentic AI Configuration")
    st.caption("Powered by Groq Meta Llama 3.1 & Safe Pandas Tool Agents.")

    provider = PROVIDER_GROQ
    st.session_state.ai_provider = PROVIDER_GROQ

    # Resolve active API key (from session, pre-defined constant, or environment)
    active_key = get_resolved_api_key(st.session_state.gemini_api_key, provider=provider)
    if not st.session_state.gemini_api_key and active_key:
        st.session_state.gemini_api_key = active_key

    api_key_input = st.text_input(
        "Groq API Key (Pre-defined):",
        value=st.session_state.gemini_api_key,
        type="password",
        placeholder="gsk_...",
        help="Pre-defined in the program. You can update or replace it at any time."
    )
    if api_key_input != st.session_state.gemini_api_key:
        st.session_state.gemini_api_key = api_key_input
        st.rerun()

    st.markdown("<small>👉 <a href='https://console.groq.com/keys' target='_blank'>Get Free Groq Key (Instant & Free)</a></small>", unsafe_allow_html=True)

    # Dedicated High-Performance Model (Single Top Performer)
    st.session_state.selected_model = "openai/gpt-oss-120b"
    st.text_input(
        "AI Model (Top Performer):",
        value="openai/gpt-oss-120b",
        disabled=True,
        help="Flagship 120B reasoning model configured for accurate, validated data analysis."
    )

    # Connection check
    c_btn, s_badge = st.columns([1, 1])
    with c_btn:
        test_conn = st.button("🔌 Test API", use_container_width=True)
    with s_badge:
        if active_key:
            st.markdown("<span style='color:#059669; font-weight:700; font-size:0.85rem;'>🟢 Key Configured</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#D97706; font-weight:700; font-size:0.85rem;'>🟡 Offline Engine</span>", unsafe_allow_html=True)

    if test_conn:
        with st.spinner("Connecting to Groq..."):
            is_ok, msg = test_llm_connection(
                api_key=st.session_state.gemini_api_key,
                provider=provider,
                model=st.session_state.selected_model
            )
            if is_ok:
                st.success(msg)
            else:
                st.error(msg)

    st.markdown("---")

    # Dataset Ingestion section
    st.markdown("### 📂 Dataset Ingestion")
    st.caption("Upload your data or select a pre-loaded sample dataset.")

    sample_choice = st.selectbox(
        "Choose a Sample Dataset:",
        ["None (Upload My Own)"] + list(SAMPLE_DATASETS.keys()),
        index=0,
        key=f"sample_select_{st.session_state.reset_id}",
    )

    uploaded_file = st.file_uploader(
        "Or Upload CSV / Excel File:",
        type=["csv", "xlsx", "xls"],
        help="Upload CSV or Excel spreadsheets up to 200MB.",
        key=f"file_upload_{st.session_state.reset_id}",
    )

    # Sheet selector for multi-sheet Excel
    sheet_name = None
    if uploaded_file and uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        sheets = get_excel_sheets(uploaded_file)
        if len(sheets) > 1:
            sheet_name = st.selectbox("Select Excel Sheet:", sheets, key=f"sheet_{st.session_state.reset_id}")

    # Ingestion handler
    if sample_choice != "None (Upload My Own)":
        sample_path = SAMPLE_DATASETS[sample_choice]
        if st.session_state.dataset_name != sample_choice:
            df, err = load_dataset(sample_path)
            if df is not None:
                st.session_state.raw_df = df
                st.session_state.cleaned_df = df.copy()
                st.session_state.dataset_name = sample_choice
                st.session_state.cleaning_audit_log = ["Loaded sample dataset without modifications."]
                st.session_state.cleaning_summary = None
                st.session_state.chat_history = []
                st.rerun()
            else:
                st.error(err)

    elif uploaded_file is not None:
        file_identifier = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.dataset_name != file_identifier:
            with st.spinner("Parsing dataset with Pandas..."):
                df, err = load_dataset(uploaded_file, sheet_name=sheet_name)
                if df is not None:
                    st.session_state.raw_df = df
                    st.session_state.cleaned_df = df.copy()
                    st.session_state.dataset_name = file_identifier
                    st.session_state.cleaning_audit_log = ["Dataset freshly uploaded. Ready for cleaning."]
                    st.session_state.cleaning_summary = None
                    st.session_state.chat_history = []
                    st.rerun()
                else:
                    st.error(err)

    st.markdown("---")
    # Clear / Reset
    if st.session_state.raw_df is not None:
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🗑️ Clear Chat", key="sidebar_clear_chat", use_container_width=True, help="Clear all previous questions and responses."):
                st.session_state.chat_history = []
                st.toast("Chat history cleared!", icon="🗑️")
                st.rerun()
        with c2:
            if st.button("🔄 Reset Data", key="sidebar_reset_data", use_container_width=True, help="Reset dataset and clear upload state so you can upload a new dataset."):
                st.session_state.reset_id = st.session_state.get("reset_id", 0) + 1
                st.session_state.raw_df = None
                st.session_state.cleaned_df = None
                st.session_state.dataset_name = None
                st.session_state.cleaning_audit_log = []
                st.session_state.cleaning_summary = None
                st.session_state.chat_history = []
                st.toast("Dataset reset! Ready for a fresh upload.", icon="🔄")
                st.rerun()




# -----------------------------------------------------------------------------
# Main Hero Header
# -----------------------------------------------------------------------------
st.markdown("""
<div class="hero-container">
    <div class="hero-title">Agentic AI-Based Automated Data Analysis & Decision Support System</div>
    <div class="hero-subtitle">
        LLM-powered tool-using agentic architecture orchestrating Goal Understanding, Execution Planning,
        Safe Data Calculations, Interactive Plotly Visualizations, Multi-Point Validation, and Executive Decision Support.
    </div>
    <div>
        <span class="badge-pill">🧠 Gemini LLM Integrated</span>
        <span class="badge-pill">🎯 Goal & Planning Agents</span>
        <span class="badge-pill">🛠️ Safe Tool-Execution Sandbox</span>
        <span class="badge-pill">🛡️ Anti-Hallucination Validation</span>
        <span class="badge-pill">📈 Dynamic Visualizations</span>
        <span class="badge-pill">💼 Data-Backed Recommendations</span>
    </div>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Landing Page: When no dataset is loaded
# -----------------------------------------------------------------------------
if st.session_state.raw_df is None:
    st.info("👈 **Get Started**: Please upload a CSV / Excel file or select one of the pre-loaded **Sample Datasets** from the sidebar.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        #### 🛍️ Try Sample: E-Commerce Product Sales
        - Features: `Product_ID`, `Product_Name`, `Category`, `Price`, `Units_Sold`, `Revenue`, `Customer_Rating`, `Region`.
        - Perfect for testing multi-agent revenue calculations, price comparisons, sales trends, and regional breakdowns!
        """)
        if st.button("Load E-Commerce Sales Dataset 🚀", use_container_width=True):
            df, _ = load_dataset(SAMPLE_DATASETS["🛍️ E-Commerce Product Sales"])
            st.session_state.raw_df = df
            st.session_state.cleaned_df = df.copy()
            st.session_state.dataset_name = "🛍️ E-Commerce Product Sales"
            st.rerun()

    with col2:
        st.markdown("""
        #### 👥 Try Sample: Employee HR & Attrition
        - Features: `Employee_ID`, `Name`, `Department`, `Job_Role`, `Salary`, `Age`, `Experience_Years`, `Attrition`.
        - Ideal for testing salary distributions, department aggregations, outlier detection, and attrition insights!
        """)
        if st.button("Load Employee HR Dataset 🚀", use_container_width=True):
            df, _ = load_dataset(SAMPLE_DATASETS["👥 Employee HR & Attrition"])
            st.session_state.raw_df = df
            st.session_state.cleaned_df = df.copy()
            st.session_state.dataset_name = "👥 Employee HR & Attrition"
            st.rerun()

    st.stop()


# -----------------------------------------------------------------------------
# Active Dataset Setup & Global Quick KPIs
# -----------------------------------------------------------------------------
raw_df = st.session_state.raw_df
active_df = st.session_state.cleaned_df if st.session_state.cleaned_df is not None else raw_df
overview = get_dataset_overview(active_df)

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Rows</div>
        <div class="metric-value">{overview['rows']:,}</div>
        <div class="metric-delta">Active Records</div>
    </div>
    """, unsafe_allow_html=True)
with kpi2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Columns</div>
        <div class="metric-value">{overview['columns']}</div>
        <div class="metric-delta">{overview['num_cols_count']} Num | {overview['cat_cols_count']} Cat</div>
    </div>
    """, unsafe_allow_html=True)
with kpi3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Missing Cells</div>
        <div class="metric-value">{overview['missing_cells']:,}</div>
        <div class="metric-delta">{overview['missing_pct']}% of total</div>
    </div>
    """, unsafe_allow_html=True)
with kpi4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Duplicates</div>
        <div class="metric-value">{overview['duplicate_rows']:,}</div>
        <div class="metric-delta">{overview['duplicate_pct']}% duplicate rate</div>
    </div>
    """, unsafe_allow_html=True)
with kpi5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Memory Footprint</div>
        <div class="metric-value">{overview['memory_usage']}</div>
        <div class="metric-delta">In-memory size</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Main Navigation Tabs
# -----------------------------------------------------------------------------
tab_understand, tab_clean, tab_eda, tab_viz, tab_analysis, tab_insights, tab_qa = st.tabs([
    "📂 Data Understanding",
    "🧹 Automated Cleaning",
    "📊 Exploratory Data Analysis",
    "📈 Data Visualization",
    "⚙️ Analysis Engine",
    "💡 Executive Insights",
    "🤖 AI Agent Chat & Decision Support",
])


# =============================================================================
# TAB 2: DATA UNDERSTANDING
# =============================================================================
with tab_understand:
    st.markdown("### 🔍 Dataset Understanding & Schema Inspection")
    st.caption("Inspect raw dimensions, schema types, missingness, and sample records.")

    prev_mode = st.radio("Preview Rows:", ["First 10 Rows", "Last 10 Rows", "Random Sample (10 Rows)"], horizontal=True)
    if prev_mode == "First 10 Rows":
        st.dataframe(active_df.head(10), use_container_width=True)
    elif prev_mode == "Last 10 Rows":
        st.dataframe(active_df.tail(10), use_container_width=True)
    else:
        st.dataframe(active_df.sample(min(10, len(active_df))), use_container_width=True)

    st.markdown("#### 📋 Detailed Column Metadata & Health")
    col_details = get_column_details(active_df)
    st.dataframe(col_details, use_container_width=True)

    if overview['missing_cells'] > 0:
        st.markdown("#### ⚠️ Missing Values by Column")
        missing_series = active_df.isna().sum()[active_df.isna().sum() > 0].sort_values(ascending=False)
        missing_df = pd.DataFrame({"Column": missing_series.index, "Missing Count": missing_series.values})
        missing_df["Missing %"] = (missing_df["Missing Count"] / len(active_df) * 100).round(2)
        st.dataframe(missing_df, use_container_width=True)
    else:
        st.success("🎉 Excellent! This dataset currently contains zero missing values.")


# =============================================================================
# TAB 3: AUTOMATED DATA CLEANING
# =============================================================================
with tab_clean:
    st.markdown("### 🧹 Automated Data Cleaning Engine")
    st.caption("Automatically detect duplicates, impute missing numerical and categorical values, and download clean data.")

    clean_col1, clean_col2 = st.columns([1, 2])

    with clean_col1:
        st.markdown("#### 🛠️ Cleaning Strategy")
        remove_dups = st.checkbox("Remove Duplicate Records", value=True)
        trim_spaces = st.checkbox("Trim Text Whitespaces", value=True)
        drop_empty_cols = st.checkbox("Drop Empty Columns", value=True)

        num_method = st.selectbox(
            "Numerical Missing Imputation:",
            ["median", "mean", "zero", "drop", "none"],
            index=0,
            help="Median is robust against outliers; Mean is standard for normal distributions.",
        )

        cat_method = st.selectbox(
            "Categorical Missing Imputation:",
            ["mode", "unknown", "drop", "none"],
            index=0,
            help="Mode fills with most frequent value; 'Unknown' assigns a placeholder label.",
        )

        btn_c1, btn_c2 = st.columns([1, 1])
        with btn_c1:
            run_clean = st.button("✨ Run Cleaning", type="primary", use_container_width=True)
        with btn_c2:
            revert_clean = st.button("↺ Revert to Raw", use_container_width=True, help="Reset cleaned data back to original raw dataset so you can clean again.")

        if run_clean:
            with st.spinner("Executing automated cleaning pipeline..."):
                cleaned, audit, summary = clean_dataset(
                    st.session_state.raw_df,
                    remove_duplicates=remove_dups,
                    num_strategy=num_method,
                    cat_strategy=cat_method,
                    trim_strings=trim_spaces,
                    drop_all_na_cols=drop_empty_cols,
                )
                st.session_state.cleaned_df = cleaned
                st.session_state.cleaning_audit_log = audit
                st.session_state.cleaning_summary = summary
                st.toast("Dataset cleaned successfully!", icon="✅")
                st.rerun()

        if revert_clean:
            st.session_state.cleaned_df = st.session_state.raw_df.copy()
            st.session_state.cleaning_audit_log = ["Reverted back to raw uploaded dataset. Ready for new cleaning."]
            st.session_state.cleaning_summary = None
            st.toast("Reverted back to raw dataset!", icon="↺")
            st.rerun()

    with clean_col2:
        st.markdown("#### 📝 Cleaning Audit Trail")
        if st.session_state.cleaning_audit_log:
            for log_entry in st.session_state.cleaning_audit_log:
                st.info(f"• {log_entry}")
        else:
            st.write("No cleaning operations performed yet.")

        if st.session_state.cleaning_summary:
            s = st.session_state.cleaning_summary
            st.markdown("#### 📊 Transformation Summary")
            diff1, diff2, diff3 = st.columns(3)
            diff1.metric("Rows Removed", f"{s['rows_removed']}", f"-{s['rows_removed']} rows")
            diff2.metric("Missing Values Resolved", f"{s['missing_resolved']}", f"-{s['missing_resolved']} nulls")
            diff3.metric("Duplicates Cleared", f"{s['initial_duplicates']}", "Cleaned")

    st.markdown("---")
    st.markdown("#### 👁️ Cleaned Dataset Preview")
    st.dataframe(st.session_state.cleaned_df.head(15), use_container_width=True)

    st.markdown("#### 💾 Export Cleaned Dataset")
    dl_col1, dl_col2, _ = st.columns([1, 1, 2])
    with dl_col1:
        csv_bytes = convert_df_to_csv(st.session_state.cleaned_df)
        st.download_button(
            label="📥 Download as CSV",
            data=csv_bytes,
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl_col2:
        excel_bytes = convert_df_to_excel(st.session_state.cleaned_df)
        st.download_button(
            label="📥 Download as Excel (.xlsx)",
            data=excel_bytes,
            file_name="cleaned_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )


# =============================================================================
# TAB 4: EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
with tab_eda:
    st.markdown("### 📊 Exploratory Data Analysis (EDA)")
    st.caption("Deep statistical profiles, distributions, correlation analysis, and outlier detection.")

    st.markdown("#### ⚡ Single-Column Measure Calculator")
    num_cols = active_df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        calc_col_selected = st.selectbox("Select a column to inspect key measures:", num_cols, index=0)
        measures = get_column_measures(active_df, calc_col_selected)
        m_col1, m_col2, m_col3, m_col4, m_col5, m_col6 = st.columns(6)
        m_col1.metric("Average (Mean)", f"{measures.get('Average', 0):,}")
        m_col2.metric("Minimum", f"{measures.get('Minimum', 0):,}")
        m_col3.metric("Maximum", f"{measures.get('Maximum', 0):,}")
        m_col4.metric("Total (Sum)", f"{measures.get('Total', 0):,}")
        m_col5.metric("Median (50%)", f"{measures.get('Median', 0):,}")
        m_col6.metric("Count", f"{measures.get('Count', 0):,}")
    else:
        st.info("No numerical columns found for measure calculations.")

    st.markdown("---")

    st.markdown("#### 📈 Numerical Summary (Descriptive Statistics)")
    num_summary = get_numerical_summary(active_df)
    if num_summary is not None:
        st.dataframe(num_summary, use_container_width=True)
    else:
        st.info("No numerical columns available.")

    st.markdown("#### 🏷️ Categorical Summary")
    cat_summary = get_categorical_summary(active_df)
    if cat_summary is not None:
        st.dataframe(cat_summary, use_container_width=True)
    else:
        st.info("No categorical columns available.")

    st.markdown("---")

    st.markdown("#### 🔗 Correlation Matrix & Heatmap")
    corr_df = get_correlation_matrix(active_df)
    if corr_df is not None:
        corr_col1, corr_col2 = st.columns([1, 1.2])
        with corr_col1:
            st.dataframe(corr_df, use_container_width=True)
        with corr_col2:
            fig_corr = create_correlation_heatmap(corr_df)
            st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("At least two numerical columns are required for correlation analysis.")

    st.markdown("#### ⚠️ Outlier Detection (Interquartile Range Method)")
    outliers_df = get_outliers_summary(active_df)
    if not outliers_df.empty:
        st.dataframe(outliers_df, use_container_width=True)
    else:
        st.info("No outliers found or insufficient sample size.")


# =============================================================================
# TAB 5: DATA VISUALIZATION
# =============================================================================
with tab_viz:
    st.markdown("### 📈 Interactive Data Visualization")
    st.caption("Select or auto-recommend charts to visually explore your dataset.")

    rec = auto_recommend_chart_and_columns(active_df)
    st.markdown(f"""
    <div class="recommend-banner">
        💡 <b>Smart Agent Recommendation:</b> {rec['reason']} (Suggested Chart: <b>{rec['chart_type']}</b>)
    </div>
    """, unsafe_allow_html=True)

    chart_types = ["Bar Chart", "Line Chart", "Pie Chart", "Scatter Plot", "Histogram", "Box Plot", "Correlation Heatmap"]
    default_chart_idx = chart_types.index(rec['chart_type']) if rec['chart_type'] in chart_types else 0

    viz_col1, viz_col2 = st.columns([1, 3])

    with viz_col1:
        st.markdown("#### 🎨 Chart Options")
        selected_chart = st.selectbox("Chart Type:", chart_types, index=default_chart_idx)

        all_columns = list(active_df.columns)
        num_cols = active_df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = active_df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()

        palette_choice = st.selectbox("Color Palette:", list(COLOR_PALETTES.keys()), index=0)

        if selected_chart == "Bar Chart":
            x_default = rec['x_col'] if rec['x_col'] in all_columns else all_columns[0]
            x_col = st.selectbox("X-Axis (Category/Label):", all_columns, index=all_columns.index(x_default))
            y_options = ["Count of records"] + num_cols
            y_col = st.selectbox("Y-Axis (Numerical Value):", y_options, index=1 if num_cols else 0)
            agg_func = st.selectbox("Aggregation:", ["sum", "mean", "count"], index=0)
            top_n = st.slider("Top N categories to show:", min_value=3, max_value=50, value=15)
            orientation = st.radio("Orientation:", ["Vertical", "Horizontal"], horizontal=True)

        elif selected_chart == "Line Chart":
            x_col = st.selectbox("X-Axis (Time / Order):", all_columns, index=0)
            y_col = st.selectbox("Y-Axis (Numerical):", num_cols, index=0 if num_cols else 0)
            color_col = st.selectbox("Group / Color By (Optional):", ["None"] + cat_cols, index=0)

        elif selected_chart == "Pie Chart":
            names_col = st.selectbox("Slice Labels (Category):", cat_cols if cat_cols else all_columns, index=0)
            values_col = st.selectbox("Slice Values (Optional Numerical):", ["Count of Records"] + num_cols, index=0)
            is_donut = st.checkbox("Donut Style", value=True)

        elif selected_chart == "Scatter Plot":
            if len(num_cols) >= 2:
                x_col = st.selectbox("X-Axis:", num_cols, index=0)
                y_col = st.selectbox("Y-Axis:", num_cols, index=1)
                color_col = st.selectbox("Color By (Optional):", ["None"] + cat_cols, index=0)
                trendline = st.checkbox("Add Trendline (OLS)", value=False)
            else:
                st.warning("Scatter plot requires at least two numerical columns.")

        elif selected_chart == "Histogram":
            x_col = st.selectbox("Numerical Column:", num_cols, index=0 if num_cols else 0)
            nbins = st.slider("Number of Bins:", min_value=5, max_value=60, value=20)
            color_col = st.selectbox("Split by Category (Optional):", ["None"] + cat_cols, index=0)

        elif selected_chart == "Box Plot":
            y_col = st.selectbox("Numerical Value:", num_cols, index=0 if num_cols else 0)
            x_col = st.selectbox("Group By (Optional Categorical):", ["None"] + cat_cols, index=0)

    with viz_col2:
        st.markdown("#### 🖼️ Visualization Canvas")
        try:
            if selected_chart == "Bar Chart":
                real_y = None if y_col == "Count of records" else y_col
                fig = create_bar_chart(
                    active_df, x_col=x_col, y_col=real_y,
                    agg_func=agg_func, orientation="h" if orientation == "Horizontal" else "v",
                    palette=palette_choice, top_n=top_n
                )
                st.plotly_chart(fig, use_container_width=True)

            elif selected_chart == "Line Chart":
                real_color = None if color_col == "None" else color_col
                fig = create_line_chart(active_df, x_col=x_col, y_col=y_col, color_col=real_color, palette=palette_choice)
                st.plotly_chart(fig, use_container_width=True)

            elif selected_chart == "Pie Chart":
                real_vals = None if values_col == "Count of Records" else values_col
                fig = create_pie_chart(active_df, names_col=names_col, values_col=real_vals, is_donut=is_donut, palette=palette_choice)
                st.plotly_chart(fig, use_container_width=True)

            elif selected_chart == "Scatter Plot":
                if len(num_cols) >= 2:
                    real_color = None if color_col == "None" else color_col
                    fig = create_scatter_plot(active_df, x_col=x_col, y_col=y_col, color_col=real_color, add_trendline=trendline, palette=palette_choice)
                    st.plotly_chart(fig, use_container_width=True)

            elif selected_chart == "Histogram":
                real_color = None if color_col == "None" else color_col
                fig = create_histogram(active_df, col=x_col, nbins=nbins, color_col=real_color, palette=palette_choice)
                st.plotly_chart(fig, use_container_width=True)

            elif selected_chart == "Box Plot":
                real_x = None if x_col == "None" else x_col
                fig = create_box_plot(active_df, y_col=y_col, x_col=real_x, palette=palette_choice)
                st.plotly_chart(fig, use_container_width=True)

            elif selected_chart == "Correlation Heatmap":
                if corr_df is not None:
                    fig = create_correlation_heatmap(corr_df)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Insufficient numerical columns for heatmap.")

        except Exception as e:
            st.error(f"Error rendering chart: {str(e)}")


# =============================================================================
# TAB 6: ANALYSIS ENGINE
# =============================================================================
with tab_analysis:
    st.markdown("### ⚙️ Analysis Engine")
    st.caption("Perform targeted aggregations, group analysis, and cross-tabulations on demand.")

    engine_mode = st.radio("Choose Analysis Mode:", ["Group Analysis (Categorical + Numerical)", "Single Column Aggregate Operation"], horizontal=True)

    if engine_mode == "Single Column Aggregate Operation":
        st.markdown("#### 🎯 Single Metric Operations")
        num_cols = active_df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            st.warning("No numerical columns found.")
        else:
            op_col1, op_col2, op_col3 = st.columns([1, 1, 1])
            with op_col1:
                target_col = st.selectbox("Target Column:", num_cols, key="op_target_col")
            with op_col2:
                operation = st.selectbox("Operation:", ["Average", "Maximum", "Minimum", "Total", "Count", "Median"], key="op_operation")
            with op_col3:
                st.write("")
                st.write("")
                run_op = st.button("Compute Operation ⚡", type="primary", use_container_width=True)

            if run_op:
                res = compute_column_operation(active_df, target_col, operation)
                if "error" in res:
                    st.error(res["error"])
                else:
                    st.markdown(f"""
                    <div class="metric-card" style="margin-top:16px;">
                        <div class="metric-label">{res['operation']} of {res['column']}</div>
                        <div class="metric-value">{res['formatted']}</div>
                        <div class="metric-delta">{res['explanation']}</div>
                    </div>
                    """, unsafe_allow_html=True)

    else:
        st.markdown("#### 👥 Group Analysis")
        st.caption("Group by a categorical column and calculate numerical aggregations for each group.")

        cat_cols = active_df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        num_cols = active_df.select_dtypes(include=[np.number]).columns.tolist()

        if not cat_cols or not num_cols:
            st.warning("Group analysis requires at least one categorical and one numerical column.")
        else:
            g_col1, g_col2, g_col3, g_col4 = st.columns(4)
            with g_col1:
                grp_col = st.selectbox("Group By (Category):", cat_cols, key="grp_col")
            with g_col2:
                val_col = st.selectbox("Aggregate Column (Numerical):", num_cols, key="val_col")
            with g_col3:
                agg_type = st.selectbox("Calculation:", ["Mean", "Sum", "Count", "Max", "Min", "Median"], key="agg_type")
            with g_col4:
                sort_order = st.selectbox("Order:", ["Highest to Lowest", "Lowest to Highest"], index=0)

            top_k = st.slider("Limit to Top N Groups:", min_value=3, max_value=50, value=10)

            grp_df, grp_err = perform_group_analysis(
                active_df,
                group_col=grp_col,
                target_col=val_col,
                aggregation=agg_type,
                sort_descending=(sort_order == "Highest to Lowest"),
                top_n=top_k
            )

            if grp_err:
                st.error(grp_err)
            elif grp_df is not None:
                st.markdown("##### 📋 Aggregated Group Results")
                r_col1, r_col2 = st.columns([1, 1.2])
                with r_col1:
                    st.dataframe(grp_df, use_container_width=True)
                with r_col2:
                    metric_label = grp_df.columns[1]
                    fig_grp = create_bar_chart(
                        grp_df, x_col=grp_col, y_col=metric_label,
                        agg_func="sum", orientation="v", palette="Cyber Violet"
                    )
                    st.plotly_chart(fig_grp, use_container_width=True)


# =============================================================================
# TAB 7: EXECUTIVE INSIGHTS
# =============================================================================
with tab_insights:
    st.markdown("### 💡 Automated Executive Insights")
    st.caption("AI-generated synthesis highlighting peaks, troughs, trends, anomalies, and structural patterns.")

    insights_list = generate_executive_insights(active_df)

    if insights_list:
        for ins in insights_list:
            ins_type = ins.get("type", "health")
            st.markdown(f"""
            <div class="insight-card {ins_type}">
                <div class="insight-header">
                    <span class="insight-title">{ins['icon']} {ins['title']}</span>
                    <span class="insight-tag">{ins['highlight']}</span>
                </div>
                <div class="insight-desc">{ins['description']}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No insights could be generated for this dataset.")




# =============================================================================
# TAB 7: AI AGENT CHAT & DECISION SUPPORT
# =============================================================================
with tab_qa:
    st.markdown("### 🤖 Agentic AI Data Analyst & Decision Support System")
    st.caption("Ask natural-language questions in your own words. The Agentic AI workflow coordinates goal understanding, task planning, safe Pandas calculations, dynamic chart creation, fact validation, and executive recommendations.")

    # Status indicator banner & Clear Chat
    stat_col, clr_col = st.columns([4.2, 0.8])
    with stat_col:
        active_key = get_resolved_api_key(st.session_state.gemini_api_key, provider=PROVIDER_GROQ)
        if active_key:
            st.markdown(f"""
            <div class="agent-status-badge agent-status-llm">
                🟢 <b>Agentic Mode Active:</b> Multi-Agent Workflow powered by <b>Groq ({st.session_state.selected_model})</b> with Safe Tool Execution & Fact Validation.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="agent-status-badge agent-status-offline">
                🟡 <b>Grounded Offline Engine:</b> Running locally with verified Python & Pandas tools. Enter a Groq API key in the sidebar for full conversational LLM reasoning!
            </div>
            """, unsafe_allow_html=True)
    with clr_col:
        if st.button("🗑️ Clear Chat", key="tab_clear_chat_top", use_container_width=True, help="Clear all previous questions and responses."):
            st.session_state.chat_history = []
            st.toast("Chat history cleared!", icon="🗑️")
            st.rerun()

    # Clickable prompt example chips
    st.markdown("##### ⚡ Quick Example Questions (Click to test):")
    chip_r1_1, chip_r1_2, chip_r1_3, chip_r1_4 = st.columns(4)
    chip_r2_1, chip_r2_2, chip_r2_3, chip_r2_4 = st.columns(4)

    q_chip = None
    if chip_r1_1.button("Average sales & revenue?", use_container_width=True):
        q_chip = "What is the average sales and revenue?"
    if chip_r1_2.button("Highest revenue product?", use_container_width=True):
        q_chip = "Which product has the highest revenue?"
    if chip_r1_3.button("Compare sales by region", use_container_width=True):
        q_chip = "Compare sales between different regions"
    if chip_r1_4.button("Identify unusual values / outliers", use_container_width=True):
        q_chip = "Identify unusual values and outliers in this dataset"

    if chip_r2_1.button("Relationship: price vs units sold", use_container_width=True):
        q_chip = "Show the relationship between price and units sold with a graph"
    if chip_r2_2.button("Total revenue by category", use_container_width=True):
        q_chip = "Total revenue broken down by category"
    if chip_r2_3.button("Important business recommendations", use_container_width=True):
        q_chip = "Give me important business insights and strategic recommendations based on this dataset"
    if chip_r2_4.button("How many records & rows?", use_container_width=True):
        q_chip = "How many records are in this dataset?"

    # Chat input
    user_query = st.chat_input("Ask any question about your data (e.g. 'Compare revenue by category and show a bar chart')...")
    active_query = q_chip or user_query

    # Query Execution
    if active_query:
        with st.spinner("🤖 Multi-Agent System coordinating: Understanding Goal ➔ Planning ➔ Calculating with Pandas ➔ Validating..."):
            use_agentic = True
            conv_history = [{"role": q, "content": a.get("answer", "")} for q, a in st.session_state.chat_history[-4:]]

            result = ask_data_analyst_agent(
                query=active_query,
                df=active_df,
                conversation_history=conv_history,
                api_key=st.session_state.gemini_api_key,
                model=st.session_state.selected_model,
                use_agentic=use_agentic
            )
            st.session_state.chat_history.append((active_query, result))

    # Display Chat History
    if st.session_state.chat_history:
        h1, h2 = st.columns([4, 1])
        with h1:
            st.markdown(f"##### 💬 Conversation History ({len(st.session_state.chat_history)} Q&A):")
        with h2:
            if st.button("🗑️ Clear History", key="tab_clear_chat_history_btn", use_container_width=True, help="Clear all previous questions and responses."):
                st.session_state.chat_history = []
                st.toast("Chat history cleared!", icon="🗑️")
                st.rerun()

        for q_text, res in reversed(st.session_state.chat_history):
            with st.chat_message("user"):
                st.markdown(f"**{q_text}**")

            with st.chat_message("assistant", avatar="🧠"):
                # 1. Headline Metric if available
                headline = res.get("headline_metric")
                if headline and headline not in ["None", "Error", ""]:
                    st.markdown(f"""
                    <div style="background:#F0FDF4; border:1px solid #BBF7D0; border-radius:10px; padding:8px 16px; margin-bottom:12px; display:inline-block;">
                        <span style="font-size:0.8rem; font-weight:700; color:#166534; text-transform:uppercase;">Calculated Headline Result:</span>
                        <span style="font-size:1.15rem; font-weight:800; color:#14532D; margin-left:8px;">{headline}</span>
                    </div>
                    """, unsafe_allow_html=True)

                # 2. Main Narrative Answer
                st.markdown(res.get("answer", "No answer generated."))

                # 3. Dynamic Chart Rendering if generated
                fig = res.get("figure")
                if fig is not None:
                    st.markdown("##### 📈 Agent-Generated Visualization:")
                    st.plotly_chart(fig, use_container_width=True)

                # 4. Supporting Data Table if generated
                res_df = res.get("data")
                if res_df is not None and isinstance(res_df, pd.DataFrame) and not res_df.empty:
                    st.markdown("##### 📋 Grounded Supporting Data Table:")
                    st.dataframe(res_df, use_container_width=True)

                # 5. Expandable Agent Execution & Verification Trace
                trace = res.get("execution_trace", [])
                elapsed = res.get("elapsed_seconds", 0)
                llm_used = res.get("is_llm_powered", False)

                with st.expander(f"🔍 Agent Execution & Verification Trace ({elapsed}s | {'LLM Active' if llm_used else 'Deterministic Grounded Mode'})"):
                    goal = res.get("goal", {})
                    plan = res.get("plan", {})
                    validation = res.get("validation", {})
                    analysis_res = res.get("analysis_result", {})

                    t_col1, t_col2 = st.columns(2)
                    with t_col1:
                        st.markdown("**🎯 Goal Understanding Agent:**")
                        st.json({
                            "Objective": goal.get("objective"),
                            "Intent": goal.get("intent"),
                            "Target Metrics": goal.get("target_metrics"),
                            "Target Dimensions": goal.get("target_dimensions"),
                            "Missing Fields Flagged": goal.get("missing_columns", [])
                        })

                    with t_col2:
                        st.markdown("**📋 Planning Agent Execution Steps:**")
                        steps = plan.get("steps", [])
                        for s in steps:
                            st.write(f"- **Step {s.get('step_number')}:** [{s.get('agent')}] {s.get('action_description')}")

                    st.markdown("---")
                    v_col1, v_col2 = st.columns(2)
                    with v_col1:
                        st.markdown("**⚙️ Data Analysis Agent (Tool Execution):**")
                        st.code(analysis_res.get("calculation_details", "N/A"), language="python")
                        st.caption(f"Tool executed: `{analysis_res.get('tool_used')}` | Status: `{analysis_res.get('status')}`")

                    with v_col2:
                        st.markdown("**🛡️ Validation Agent (Fact-Checking):**")
                        st.write(f"- Status: **{'✅ VALIDATED' if validation.get('is_valid') else '⚠️ FLAGGED'}**")
                        st.write(f"- Grounded in Data: **{'Yes' if validation.get('grounded_in_data') else 'No'}**")
                        checks = validation.get("checks_passed", [])
                        for chk in checks[:3]:
                            st.caption(f"✓ {chk}")
                        warnings = validation.get("warnings", [])
                        for w in warnings:
                            st.warning(w)
    else:
        st.info("💡 Ask any question above or click one of the suggested example queries to see the multi-agent workflow in action!")
