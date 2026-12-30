# Agentic AI System for Automated Data Analysis

**Tech stack:** Python, LangChain, LangGraph, LLMs, SQL, Pandas, SciPy, FastAPI.

A simple, interview-ready sales analytics application. A user selects the included sales CSV or uploads a CSV, asks a question in natural language, and gets a calculated answer, evidence table, chart where appropriate, SQL and agent execution trace.

## Architecture

```mermaid
flowchart TD
    Q[User Question + CSV / Database] --> S[LangGraph Supervisor]
    S --> P[Planner Agent — LangChain]
    P --> V[Validator Agent]
    V -->|Invalid plan| R[Repair Agent]
    R -->|Revalidate revised plan| V
    V -->|Valid plan| E[Execution Agent — SQL / Pandas / SciPy]
    E --> A[Reporting Agent — LangChain]
    A --> F[FastAPI Dashboard]
    V -.->|Unresolved| A
```

Exactly one graph manages the stages. The planner uses a LangChain prompt, configured LLM and Pydantic structured output parser. The validator checks the plan against the actual schema and permits only constrained, read-only operations. On an invalid plan the repair agent asks the LLM to revise it once, then LangGraph returns it to validation. The execution agent invokes a LangChain SQL, Pandas or SciPy tool. The reporting agent is a LangChain runnable that builds insights from computed evidence, not invented numerical claims. Unsafe/unsupported or unrepaired requests are rejected without execution. No additional planner, alternative graph engine, ML model or unrelated benchmark is included.

## Dataset: simple sales CSV

[`data/sales.csv`](data/sales.csv) contains 12 synthetic sales transactions and four columns: region, product, units and revenue (INR in this demonstration). Three regions (North, South, West) and two products (Laptop, Phone). These are illustrative values, not real company data.

| Region | Product | Units | Revenue |
|---|---|---:|---:|
| North | Laptop | 2 | 100,000 |
| North | Phone | 4 | 80,000 |
| South | Laptop | 1 | 50,000 |
| West | Laptop | 3 | 150,000 |

The uploaded CSV is processed locally; SQLite is created in memory for read-only SQL. The LLM receives only the question and column schema, not raw rows. Do not use sensitive schema names or include private data in questions; disable third-party tracing for sensitive material.

## Run

Python 3.11 or 3.12.

```bash
git clone https://github.com/Akhil-2024/agent-based-data-analysis.git
cd agent-based-data-analysis
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

# Linux/macOS: configure your OpenAI-compatible provider
export LLM_API_KEY="<your-key>"
export LLM_MODEL="gpt-4o-mini"
# Optional: export LLM_BASE_URL="https://api.openai.com/v1"
python -m uvicorn src.api:app --reload
```

In Windows PowerShell use `$env:LLM_API_KEY = "<your-key>"` and `$env:LLM_MODEL = "gpt-4o-mini"`. Never commit keys. A provider supporting JSON response mode is required. Open http://127.0.0.1:8000 or Swagger at http://127.0.0.1:8000/docs.

## Interview demo

Ask **"Total revenue by region"**. The expected plan is:

```json
{"intent":"group","columns":["revenue"],"group":"region","agg":"sum"}
```

The validator checks the two columns. The SQL tool constructs a safe aggregate query; the reporting runnable calculates which region has the largest total from the evidence.

| Region | Total revenue |
|---|---:|
| North | 290,000 |
| South | 210,000 |
| West | 430,000 |

West has the largest revenue. Try these questions to demonstrate each analytical tool:

| Question | Tool |
|---|---|
| Total revenue by region | SQLite grouped aggregation |
| Average revenue by product | SQLite grouped aggregation |
| How many records? | SQLite row count |
| Top 3 revenue values | SQLite ranking |
| Describe revenue | Pandas descriptive statistics |
| Correlation between units and revenue | SciPy Pearson correlation |

## Testing

```bash
python -m unittest discover -s tests -v
```

The test suite uses the real LangGraph graph and LangChain prompt/parser/tools, with mocked provider responses at the network boundary or injected fake models. It verifies plan validation, repair/revalidation, unsafe rejection, SQL protection, sales totals, Pandas/SciPy calculations, API upload and dashboard. A live provider call requires a configured API key and is not covered by network-free tests. Supported scope is one analysis per request; no joins, forecasting, filters, arbitrary generated code or free-form database modifications.

## Source files

- `src/agents.py` — LangGraph supervisor and the six workflow stages.
- `src/langchain_agents.py` — LLM plan and repair chains, analytical tools, evidence reporter.
- `src/planner.py` — typed plan and validator.
- `src/tools.py` — safe SQLite, Pandas and SciPy calculations.
- `src/data.py` — sales CSV, schema and upload handling.
- `src/api.py`, `src/index.html` — FastAPI dashboard.
- `docs/interview.md` — concise interview walkthrough.

