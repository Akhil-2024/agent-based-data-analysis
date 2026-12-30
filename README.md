# Agentic AI System for Automated Data Analysis

**Tech stack:** Python, LangChain, LangGraph, LLMs, SQL, Pandas, SciPy, FastAPI.

A simple, interview-ready restaurant analytics application. A user selects the included restaurant CSV or uploads a CSV, asks a question in natural language, and gets a calculated answer, evidence table, chart where appropriate, SQL and agent execution trace.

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

## Real-world dataset: Restaurant Tips

[`data/restaurant_tips.csv`](data/restaurant_tips.csv) includes all 244 observations from the historical Restaurant Tips dataset collected by a waiter over several months in one restaurant. The data was published in Bryant and Smith (1995), *Practical Data Analysis: Case Studies in Business Statistics*.

To keep the interview example simple, the project retains four unmodified source columns: day, meal time, total_bill (USD), and tip (USD). All original rows are retained; only sex, smoker and size columns are omitted. No artificial transactions, currency conversions or invented values have been added.

Sources: [Seaborn tips.csv](https://github.com/mwaskom/seaborn-data/blob/master/tips.csv), [R documentation and provenance](https://search.r-project.org/CRAN/refmans/reshape/html/tips.html). The CSV was retrieved from the Seaborn repository (source blob 1280a10886c1f858b29c1be1740619cdef3d6be1).

| Day | Meal time | Total bill (USD) | Tip (USD) |
|---|---|---:|---:|
| Sun | Dinner | 16.99 | 1.01 |
| Sun | Dinner | 10.34 | 1.66 |
| Sun | Dinner | 21.01 | 3.50 |
| Sun | Dinner | 23.68 | 3.31 |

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

Ask **"Total bill amount by day"**. The expected plan is:

```json
{"intent":"group","columns":["total_bill"],"group":"day","agg":"sum"}
```

The validator checks the two columns. The SQL tool constructs a safe aggregate query, and the reporting runnable identifies which day has the highest recorded total bill amount.

| Day | Recorded bills | Total bill amount (USD) |
|---|---:|---:|
| Fri | 19 | 325.88 |
| Sat | 87 | 1,778.40 |
| Sun | 76 | 1,627.16 |
| Thur | 62 | 1,096.33 |
| **Total** | **244** | **4,827.77** |

Saturday has the largest observed aggregate in this dataset. The recorded counts differ by day; these results are not the restaurant's total revenue or a claim about typical daily sales.

| Question | Tool |
|---|---|
| Total bill amount by day | SQLite grouped aggregation |
| Average tip by day | SQLite grouped aggregation |
| How many records? | SQLite row count |
| Top 3 total_bill values | SQLite ranking |
| Describe total_bill | Pandas descriptive statistics |
| Correlation between total_bill and tip | SciPy Pearson correlation |

## Testing

```bash
python -m unittest discover -s tests -v
```

The test suite uses the real LangGraph graph and LangChain prompt/parser/tools, with mocked provider responses at the network boundary or injected fake models. It verifies plan validation, repair/revalidation, unsafe rejection, SQL protection, observed bill totals, Pandas/SciPy calculations, API upload and dashboard. A live provider call requires a configured API key and is not covered by network-free tests. Supported scope is one analysis per request; no joins, forecasting, filters, arbitrary generated code or free-form database modifications.

## Source files

- `src/agents.py` — LangGraph supervisor and the six workflow stages.
- `src/langchain_agents.py` — LLM plan and repair chains, analytical tools, evidence reporter.
- `src/planner.py` — typed plan and validator.
- `src/tools.py` — safe SQLite, Pandas and SciPy calculations.
- `src/data.py` — restaurant CSV, schema and upload handling.
- `src/api.py`, `src/index.html` — FastAPI dashboard.
- `docs/interview.md` — concise interview walkthrough.

