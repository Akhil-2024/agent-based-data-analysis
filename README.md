# Agentic AI System for Automated Data Analysis

**Tech stack:** Python, LangChain, LangGraph, LLMs, SQL, Pandas, SciPy, FastAPI.

A simple, interview-ready e-commerce analytics application. A user selects the included online retail CSV or uploads a CSV, asks a question in natural language, and gets a calculated answer, evidence table, chart where appropriate, SQL and agent execution trace.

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

## Real-world dataset: UCI Online Retail

[`data/online_retail.csv`](data/online_retail.csv) is derived directly from the original [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online-retail) (541,909 line-item records from a UK-based online retailer, December 2010–December 2011). The full dataset is real commercial transaction data, licensed CC BY 4.0.

For a simple, reproducible interview demo, I retained the first 3,108 contiguous source rows dated 1 December 2010. I excluded 36 cancellation or nonpositive quantity/price rows and retained 3,072 positive-sale line items across 7 countries. Three original fields are retained (Country, Quantity, UnitPrice, renamed `country`, `quantity`, `unit_price`); `sales_amount = quantity × unit_price` is derived in GBP. There are no invented transactions or values. The data is a bounded demonstration subset, not the retailer's full-year or net revenue.

| Country | Quantity | Unit price (GBP) | Sales amount (GBP) |
|---|---:|---:|---:|
| United Kingdom | 6 | 2.55 | 15.30 |
| United Kingdom | 6 | 3.39 | 20.34 |
| United Kingdom | 8 | 2.75 | 22.00 |
| United Kingdom | 6 | 3.39 | 20.34 |

**Data attribution:** Chen, D. (2015). *Online Retail*. UCI Machine Learning Repository. [DOI: 10.24432/C5BW33](https://doi.org/10.24432/C5BW33). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original workbook: [Online Retail.xlsx in UCI ZIP](https://archive.ics.uci.edu/static/public/352/online+retail.zip). Changes: selected opening-day rows, excluded nonpositive/cancelled lines, projected columns, derived the line sales amount, exported to CSV.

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

Ask **"Total sales amount by country"**. The expected plan is:

```json
{"intent":"group","columns":["sales_amount"],"group":"country","agg":"sum"}
```

The validator checks the two columns. The SQL tool constructs a safe aggregate query, and the reporting runnable identifies which country has the highest recorded positive sales amount.

| Country | Sales line items | Sales amount (GBP) |
|---|---:|---:|
| United Kingdom | 2,927 | 54,818.08 |
| Norway | 73 | 1,919.14 |
| France | 20 | 855.86 |
| EIRE | 21 | 555.38 |
| Australia | 14 | 358.25 |
| Germany | 15 | 261.48 |
| Netherlands | 2 | 192.60 |
| **Total** | **3,072** | **58,960.79** |

United Kingdom has the highest observed amount for this subset. These are positive sales line totals, not profit or net revenue. Wholesale orders and differences in line counts affect comparisons.

| Question | Tool |
|---|---|
| Total sales amount by country | SQLite grouped aggregation |
| Average unit price by country | SQLite grouped aggregation |
| Total quantity by country | SQLite grouped aggregation |
| How many records? | SQLite row count (line items, not distinct orders) |
| Top 3 sales amounts | SQLite ranking |
| Describe sales amount | Pandas descriptive statistics |
| Correlation between quantity and unit price | SciPy Pearson correlation |

## Testing

```bash
python -m unittest discover -s tests -v
```

The test suite uses the real LangGraph graph and LangChain prompt/parser/tools, with mocked provider responses at the network boundary or injected fake models. It verifies plan validation, repair/revalidation, unsafe rejection, SQL protection, observed retail sales totals, Pandas/SciPy calculations, API upload and dashboard. A live provider call requires a configured API key and is not covered by network-free tests. Supported scope is one analysis per request; no joins, forecasting, filters, arbitrary generated code or free-form database modifications.

## Source files

- `src/agents.py` — LangGraph supervisor and the six workflow stages.
- `src/langchain_agents.py` — LLM plan and repair chains, analytical tools, evidence reporter.
- `src/planner.py` — typed plan and validator.
- `src/tools.py` — safe SQLite, Pandas and SciPy calculations.
- `src/data.py` — online retail CSV, schema and upload handling.
- `src/api.py`, `src/index.html` — FastAPI dashboard.
- `docs/interview.md` — concise interview walkthrough.

