# 🧠 Agentic AI-Based Automated Data Analysis and Decision Support System

An enterprise-ready, LLM-powered **Agentic AI Data Analysis and Decision Support System** built with **Python**, **Streamlit**, **Pandas**, and the **Google Gemini API**.

The system replaces rigid, predefined question templates with an intelligent, tool-using multi-agent workflow that understands user questions in natural language, formulates task execution plans, computes mathematically verified results using controlled Pandas tools, generates interactive Plotly visualizations, enforces anti-hallucination guardrails, and provides grounded business recommendations.

---

## 🏗️ Agentic AI Architecture

The system orchestrates six specialized, communicating agents in a staged pipeline:

```
                            User Natural Language Question
                                          │
                                          ▼
                      ┌───────────────────────────────────────┐
                      │      1. Goal Understanding Agent      │
                      │  - Parses objective & intent          │
                      │  - Detects metrics, dimensions, filters│
                      │  - Flags non-existent columns         │
                      └───────────────────┬───────────────────┘
                                          │
                                          ▼
                      ┌───────────────────────────────────────┐
                      │          2. Planning Agent            │
                      │  - Decomposes into ordered tasks      │
                      │  - Selects specialized data tools     │
                      │  - Defines parameters & dependencies  │
                      └───────────────────┬───────────────────┘
                                          │
                                          ▼
                      ┌───────────────────────────────────────┐
                      │       3. Data Analysis Agent          │
                      │  - Safe AST-validated execution sandbox│
                      │  - metric_calculation, group_by_agg   │
                      │  - correlation_analysis, anomaly_iqr  │
                      └───────────────────┬───────────────────┘
                                          │
                        ┌─────────────────┴─────────────────┐
                        │                                   │
                        ▼                                   ▼
          ┌───────────────────────────┐       ┌───────────────────────────┐
          │  4. Visualization Agent   │       │   5. Validation Agent     │
          │ - Evaluates visual intent │       │ - Fact-checks results     │
          │ - Builds interactive      │       │ - Verifies data grounding │
          │   Plotly figures          │       │ - Enforces anti-halluc    │
          └─────────────┬─────────────┘       └─────────────┬─────────────┘
                        │                                   │
                        └─────────────────┬─────────────────┘
                                          │
                                          ▼
                      ┌───────────────────────────────────────┐
                      │          6. Response Agent            │
                      │  - Synthesizes executive explanation  │
                      │  - Displays tables, figures & KPIs    │
                      │  - Formulates grounded business tips  │
                      └───────────────────────────────────────┘
```

---

## 🤖 The Six Specialized Agents

| # | Agent Name | Primary Responsibility | Grounding / Tooling Mechanism |
|---|------------|------------------------|-------------------------------|
| **1** | **Goal Understanding Agent** (`modules/agent_planner.py`) | Analyzes user queries, extracts target numerical metrics, categorical dimensions, date fields, filter conditions, and checks whether the query requires information outside the dataset schema. | Compares user terms against real DataFrame column names; flags missing/unsupported fields to prevent hallucinated assumptions. |
| **2** | **Planning Agent** (`modules/agent_planner.py`) | Deconstructs analytical objectives into an ordered, step-by-step task sequence; selects specific tools (`calculate_metric`, `group_and_aggregate`, `correlation_analysis`, `detect_anomalies`, `safe_pandas_exec`, `generate_chart`). | Emits deterministic, structured execution plans with typed parameters. |
| **3** | **Data Analysis Agent** (`modules/data_analysis_agent.py`) | Executes analytical calculations strictly on the in-memory Pandas DataFrame. Never guesses or approximates values. | Controlled tool execution library + Safe Python AST sandbox (blocks OS calls, arbitrary imports, dunders, and dangerous primitives). |
| **4** | **Visualization Agent** (`modules/visualization_agent.py`) | Selects and designs interactive Plotly charts (Bar, Line, Scatter with OLS trendline, Pie/Donut, Histogram, Box Plot, Heatmap) tailored to the analytical output. | Direct integration with Plotly Graph Objects & Express with modern color palettes. |
| **5** | **Validation Agent** (`modules/validation_agent.py`) | Verifies calculation outputs against the raw dataset, checks for empty subsets or NaN results, checks for hallucinated columns, and validates mathematical bounds. | Independent verification pass; asserts values match `df[col].min()`, `df[col].max()`, `df[col].mean()`, etc. |
| **6** | **Response Agent** (`modules/response_agent.py`) | Synthesizes verified analytical findings into an executive-level English response with headline figures, breakdown summaries, and actionable business recommendations. | Grounded narrative synthesis powered by Gemini with fallback to deterministic templates. |

---

## 🌟 Preserved Working Features

1. **📂 Dataset Ingestion**:
   - Accepts CSV (`.csv`) and Excel (`.xlsx`, `.xls`) files up to 200MB.
   - Character encoding fallback (`utf-8`, `latin1`).
   - Multi-sheet workbook selector.
   - Built-in 1-click sample datasets (*E-Commerce Sales* and *Employee HR & Attrition*).
2. **🔍 Data Understanding**:
   - Summary cards: Total rows, columns, missing cells, duplicates, memory footprint.
   - Data preview (First 10, Last 10, Random Sample).
   - Detailed column metadata (Pandas dtype, inferred type, non-null count, missing %, unique count).
3. **🧹 Automated Data Cleaning**:
   - Duplicate removal.
   - Missing numerical imputation (Median, Mean, Zero, Drop, None).
   - Missing categorical imputation (Mode, "Unknown", Drop, None).
   - Text whitespace trimming & empty column removal.
   - Step-by-step cleaning audit trail.
   - Download cleaned dataset as CSV or Excel.
4. **📊 Exploratory Data Analysis (EDA)**:
   - Descriptive numerical statistics (Count, Mean, Std Dev, Min, 25%, Median, 75%, Max, Sum, IQR, Skewness, Kurtosis).
   - Categorical profiling (Mode, Unique counts, Dominance %).
   - Single-column instant KPI measure calculator.
   - Correlation matrix & interactive Plotly heatmap.
   - Statistical outlier detection via Interquartile Range (IQR).
5. **📈 Interactive Data Visualization**:
   - Smart recommendation engine that auto-detects column pairs and optimal chart types.
   - Bar, Line, Pie/Donut, Scatter, Histogram, Box Plot, and Correlation Heatmaps.
   - Curated color palettes (*Cyber Violet*, *Emerald Mint*, *Ocean Blue*, *Sunset Warm*, *Monochrome Dark*).
6. **⚙️ Analysis Engine**:
   - Single-column metric aggregations.
   - Multi-group breakdown analysis with percentage share calculations and automatic ranking.
7. **💡 Executive Insights**:
   - Automated business insight synthesis (Data Health score, Peaks & Baselines, Market Dominance, Correlation Alerts, Anomaly flags).
8. **⚡ Preserved Rule-Based Query Engine**:
   - Retained as an offline fallback engine (`answer_question_rule_based`) ensuring the application remains 100% functional without an internet connection or API key.

---

## 📁 Project Structure

```
Final implementation/
│
├── app.py                      # Streamlit application layout & UI orchestration
├── requirements.txt            # Python package dependencies
├── style.css                   # Custom CSS styling, badges, cards, and animations
├── README.md                   # Comprehensive system documentation
├── test_agent.py               # Complete automated test suite
│
├── modules/                    # Modular components & agent implementations
│   ├── __init__.py
│   ├── llm_service.py          # Gemini API client (SDK + direct REST fallback)
│   ├── agent_planner.py        # Goal Understanding Agent & Planning Agent
│   ├── data_analysis_agent.py  # Data Analysis Agent (Safe tools & AST sandbox)
│   ├── visualization_agent.py  # Visualization Agent (Dynamic Plotly generation)
│   ├── validation_agent.py     # Validation Agent (Grounding & Anti-Hallucination)
│   ├── response_agent.py       # Response Agent (Executive synthesis & Recommendations)
│   ├── agent_orchestrator.py   # Multi-Agent Workflow Coordinator & Execution Trace
│   ├── qa_agent.py             # Unified QA interface (Agentic + Preserved Rule-Based)
│   ├── data_loader.py          # CSV/Excel ingestion & encoding handler
│   ├── data_understanding.py   # Dataset dimensions, data types, and health overview
│   ├── data_cleaning.py        # Automated cleaning pipeline, imputation & export
│   ├── eda_engine.py           # Statistical profiling, correlations & outliers
│   ├── visualizer.py           # Core Plotly visualization rendering library
│   ├── analysis_engine.py      # Aggregations, group-by operations, and pivot tables
│   └── insight_generator.py    # Automated executive narrative insights
│
└── sample_data/                # Built-in realistic datasets
    ├── products_sales.csv      # E-Commerce dataset (26 rows, missing values, duplicates)
    └── employee_attrition.csv  # HR & Attrition dataset (20 rows, multi-category)
```

---

## 🚀 Setup & Installation Instructions

### 1. Prerequisites
- **Python**: Version 3.10, 3.11, 3.12, or 3.13.
- **Git** (optional).

### 2. Clone or Navigate to Project
```bash
cd "Final implementation"
```

### 3. Create a Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🔑 Google Gemini API Configuration

You can configure your Google Gemini API key in any of the following convenient ways (priority order):

### Option A: Direct Streamlit UI (Fastest)
1. Launch the application.
2. In the left sidebar, enter your API key in the **Google Gemini API Key** password field.
3. Click **🔌 Test API** to verify connectivity.
4. The key is securely stored in the active session memory and is **never logged or hardcoded**.

### Option B: Environment Variable
Set the environment variable in your terminal:
```bash
# Windows PowerShell
$env:GEMINI_API_KEY="your-gemini-api-key-here"

# Windows Command Prompt
set GEMINI_API_KEY=your-gemini-api-key-here

# macOS / Linux
export GEMINI_API_KEY="your-gemini-api-key-here"
```

### Option C: `.env` File
Create a `.env` file in the project root directory:
```env
GEMINI_API_KEY=your-gemini-api-key-here
```

### Option D: Streamlit Secrets
Create `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "your-gemini-api-key-here"
```

> **Note:** If no API key is supplied, the system seamlessly operates in **Hybrid Grounded Mode**, utilizing the deterministic multi-agent workflow and rule-based semantic engine so the user can test the app immediately without barriers.

---

## ▶️ Running the Application

Launch the Streamlit dashboard:
```bash
streamlit run app.py
```
The application will open automatically in your browser at:
`http://localhost:8501`

---

## 🧪 Running the Verification Test Suite

Run the comprehensive automated test suite covering all six agents, edge cases, and both datasets:
```bash
python test_agent.py
```
Expected output:
```
======================================================================
🤖 STARTING AGENTIC AI DATA ANALYSIS SYSTEM VERIFICATION SUITE
======================================================================
...
✓ Tool 'calculate_metric': Max Revenue = 20,999.40 for 4K Ultra HD Monitor 27-inch
✓ Tool 'group_and_aggregate': Top Region = West (87,295.25)
✓ Tool 'correlation_analysis': Price vs Units_Sold = -0.73 (Strong Negative)
✓ Security Guardrail: Successfully blocked dangerous code: 'Forbidden function call or name: '__import__''
✓ Anti-Hallucination Check: Successfully flagged unanswerable query
✓ All 6 Agent Steps Verified
✓ Dataset 1 (E-Commerce) Verified
✓ Dataset 2 (Employee HR) Verified
======================================================================
🎉 ALL AGENTIC AI SYSTEM TESTS PASSED SUCCESSFULLY! (100% PASS RATE)
======================================================================
```

---

## 💬 Sample Testing Questions

You can ask any question in natural language. Here are verified examples across the sample datasets:

### Dataset 1: E-Commerce Product Sales
| Category | Natural-Language Question | What the Agents Do |
|----------|---------------------------|---------------------|
| **Calculation** | *"What is the average sales?"* | **Goal Agent** targets `Revenue` / `Price`; **Analysis Agent** runs `df['Revenue'].mean()`; **Validation Agent** confirms `11,156.36`. |
| **Ranking** | *"Which product has the highest revenue?"* | **Goal Agent** sets `max`; **Analysis Agent** locates `4K Ultra HD Monitor 27-inch` at `$20,999.40`. |
| **Comparison** | *"Compare sales between different regions"* | **Planning Agent** triggers `group_and_aggregate`; **Visualization Agent** builds a Region Bar Chart; **Response Agent** highlights West at `$87,295.25`. |
| **Correlation** | *"Show the relationship between price and units sold with a graph"* | **Analysis Agent** calculates `r = -0.73`; **Visualization Agent** plots Scatter with OLS regression trendline. |
| **Anomalies** | *"Identify unusual values in this dataset"* | **Analysis Agent** uses IQR; detects 1 outlier in `Units_Sold` (`420 units`). |
| **Strategy** | *"Give me important business insights and recommendations"* | **Response Agent** synthesizes top categories, price-elasticity insights, and inventory actions. |
| **Guardrail Check** | *"What is the company's total net profit?"* | **Goal & Validation Agents** catch that `profit` does NOT exist in the dataset; politely informs user without hallucinating. |

### Dataset 2: Employee HR & Attrition
| Category | Natural-Language Question | What the Agents Do |
|----------|---------------------------|---------------------|
| **Calculation** | *"What is the average salary?"* | Computes mean salary across all active records (`$83,052.63`). |
| **Grouping** | *"Compare average salary by department"* | Groups by `Department`; renders Bar Chart ranking Engineering ($105,500) and Finance ($80,000). |
| **Distribution**| *"Show the distribution of employee age"* | **Visualization Agent** renders Histogram distribution of ages (mean: 33.5 yrs). |
| **Outliers** | *"Identify outliers in salary"* | Analyzes salary quartiles with IQR; confirms 0 outliers. |

---

## 🛡️ Safe Tool Execution & Anti-Hallucination Guardrails

1. **AST-Validated Code Sandbox**:
   - Any dynamic Pandas code generated by the agent pipeline is parsed into an Abstract Syntax Tree (AST) before execution.
   - Explicitly rejects `import`, `exec`, `eval`, `open`, `__import__`, `globals()`, `locals()`, OS system calls, and dunder attribute traversals.
2. **Fact-Checking & Mathematical Grounding**:
   - Numerical claims in the response are asserted against raw DataFrame operations.
   - Extremes (Min/Max) are matched to real row indices and verified with `s.idxmax()` / `s.idxmin()`.
3. **Missing Column Awareness**:
   - If a user asks about fields not in the dataset (e.g. "profit", "shipping cost", "churn rate"), the system immediately identifies the missing columns and alerts the user rather than guessing or fabricating numbers.

---

## 🎬 Project Demonstration Steps

1. **Launch App**: Run `streamlit run app.py`.
2. **Configure API Key**: Enter your Gemini API key in the sidebar and click **🔌 Test API** to receive the green confirmation badge.
3. **Load Sample Dataset**: Click **Load E-Commerce Sales Dataset 🚀** on the landing page.
4. **Inspect Overview**: Notice the real-time KPI metrics banner (Total Rows, Columns, Missing Cells, Duplicates, Memory Footprint).
5. **Explore Cleaning**: Click the **🧹 Automated Cleaning** tab, select **Median** numerical imputation, and click **✨ Run Automated Cleaning** to see duplicates and nulls resolved in the audit log.
6. **Chat with AI Data Analyst**:
   - Go to the **🤖 AI Agent Chat & Decision Support** tab.
   - Click one of the quick test chips (e.g. *"Which product has highest revenue?"*).
   - Expand the **🔍 Agent Execution & Verification Trace** accordion to see the step-by-step reasoning: Goal Identified -> Execution Plan -> Exact Pandas Code -> Validation Passed -> Response Synthesis.
   - Type a custom question: *"Compare sales by region and show a chart"*.
   - View the generated interactive Plotly bar chart and supporting data table.
7. **Test Edge Case**: Ask *"What was our total profit margin?"* and observe the Validation Agent politely flagging that `profit` is not part of the dataset columns.

---

## 🔮 Limitations & Future Enhancements

### Current Limitations
- Supports tabular datasets (CSV and Excel formats); unstructured data (PDFs, raw audio/video) is not supported.
- Code execution is intentionally constrained to Pandas and NumPy functions for security.

### Planned Enhancements
- **Multi-Dataset Joins**: Agentic orchestration across multiple uploaded relational tables using foreign key discovery.
- **Predictive ML Agent**: Integration with Scikit-Learn for automated classification and regression forecasting directly from chat.
- **Exportable PDF Reports**: Automated generation of comprehensive PDF executive briefing dossiers containing generated Plotly charts and narrative findings.
