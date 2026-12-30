# Agentic AI System for Automated Data Analysis

A schema-grounded agentic analytics application built with **Python, LangChain, LangGraph, LLMs, SQL, Pandas, SciPy and FastAPI**. Ask questions in natural language about the bundled UCI Wine dataset or upload a CSV. The system plans, validates, computes and reports results with tables, charts, SQL and an execution trace.

## Features

- **LangGraph orchestration**: a real compiled state graph coordinates supervisor, planner, validator, repair, execution and reporter nodes with conditional routing.
- **LangChain planning**: the opt-in LLM path uses a chat prompt, OpenAI-compatible model adapter and strict Pydantic structured-output parser.
- **LangChain analytical tools**: bounded `StructuredTool` instances wrap read-only SQL, Pandas/NumPy/SciPy and profiling functions. The graph selects tools by validated intent, not by arbitrary model-generated code.
- **Hybrid fallback**: offline TF-IDF/logistic-regression planning with schema rules runs by default with no paid API key; it can also repair a failed LLM plan once.
- **Evidence-first reporting**: an evidence-only LangChain runnable creates a deterministic report. Numerical calculations are never delegated to the LLM.
- **FastAPI dashboard, CLI and Swagger**: inspect the plan, execution engine, planner used, selected tool, evidence and safe rejection paths.

## Architecture

```mermaid
flowchart TD
    A[Question + CSV or Wine dataset] --> S[Supervisor: input policy]
    S -->|Accepted| P[Planner: LangChain LLM or local ML]
    S -->|Blocked| O[Reporter: abstain]
    P --> V[Validate typed plan against schema]
    V -->|Valid| E[LangChain StructuredTool dispatcher]
    V -->|Invalid LLM plan, not yet repaired| R[Local ML fallback]
    R --> V
    V -->|Unresolved| O
    E -->|SQL| SQL[Read-only SQLite]
    E -->|Statistics| ST[Pandas + NumPy + SciPy]
    E -->|Profile| D[Data quality]
    SQL --> F[Evidence-only report: LangChain runnable]
    ST --> F
    D --> F
    F --> UI[FastAPI dashboard / CLI]
    O --> UI
```

LangGraph is the default engine. A native Python reference orchestrator implements the same nodes and routing for comparison. Both engines use real LangChain analytical tools. Repair is bounded to one local attempt, followed by revalidation; failures return no invented numerical result.

## Quick start

Python 3.11 or 3.12 recommended. Development tests used Python 3.12.

```bash
git clone https://github.com/Akhil-2024/agent-based-data-analysis.git
cd agent-based-data-analysis
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn src.api:app --reload
```

Open http://127.0.0.1:8000 for the dashboard or http://127.0.0.1:8000/docs for Swagger.

### Offline demo (no key required)

```bash
python -m src.cli "Average alcohol by cultivar"
python -m src.cli "Average revenue by region" --csv experiments/demo_sales.csv
python -m src.cli "Correlation between alcohol and proline"
python -m src.cli "Missing values"
```

For the synthetic sales CSV, the grouped means are North 39,666.67, South 48,333.33, West 59,000.00. The default graph returns `engine: langgraph`, `planner_used: local` and `selected_tool: sql_analytics`.

### Enable LangChain LLM planning

Use an OpenAI-compatible chat-completions provider that supports JSON response mode. Set environment variables **only locally**:

```bash
# Linux/macOS
export LLM_API_KEY="<your-key>"
export LLM_MODEL="gpt-4o-mini"
# Optional: export LLM_BASE_URL="https://api.openai.com/v1"
python -m src.cli "Average revenue by region" --csv experiments/demo_sales.csv --mode llm
```

For PowerShell use `$env:LLM_API_KEY = "<your-key>"` and `$env:LLM_MODEL = "gpt-4o-mini"`. Restart the backend after configuring it; select LangChain LLM in the dashboard. Never commit secrets. A missing key, request failure or invalid plan triggers at most one offline repair; inspect `planner_used`, `repaired` and the trace to distinguish successful LLM planning from a fallback.

The planner sends the question and schema metadata (column names, types, missing-value counts) to the configured provider; it does not send raw dataset rows. Do not include sensitive information in questions or schema metadata. Disable third-party tracing for sensitive data.

### API

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"question":"Average alcohol by cultivar","engine":"langgraph","mode":"local"}'
```

| Endpoint | Description |
|---|---|
| GET / | Interactive dashboard |
| GET /health | Liveness |
| GET /dataset | Bundled dataset schema |
| POST /analyze | Analyze question; optional raw CSV text, planner mode and engine |

Planner modes: `local` (default), `llm`, `baseline`, `ml_only`. Engines: `langgraph` (default), `native`. Results include status, plan, planner used, selected tool, repaired flag, table/chart/SQL, trace and latency.

### Docker

```bash
docker build -t agentic-data-analysis .
docker run --rm -p 8000:8000 agentic-data-analysis
# For optional LLM mode, pass provider env vars at runtime, never at build time.
```

## Dataset and supported operations

[UCI Wine Recognition](https://archive.ics.uci.edu/dataset/109/wine), bundled through scikit-learn: 178 observations, 13 numeric attributes and one categorical cultivar (14 columns). The CSV importer normalizes headers, checks duplicate names, replaces nonfinite numeric values, and enforces 2 MB, 50,000 rows and 80 columns.

| Task | Example | Implementation |
|---|---|---|
| Count | How many records? | SQLite |
| Grouped aggregation | Average revenue by region | SQLite / Pandas median |
| Summary | Describe magnesium | Pandas / NumPy |
| Correlation | Correlation between alcohol and proline | SciPy Pearson r |
| Ranking | Top 5 proline values | SQLite |
| Hypothesis test | Welch t-test for alcohol by cultivar class_0 and class_1 | SciPy |
| Profile | Missing values | Pandas |

## Evaluation and tests

```bash
python -m unittest discover -s tests -v
python -m experiments.evaluate
python -m experiments.challenge
```

The main benchmark contains 30 supported tasks and 10 invalid/unsupported questions, compared against independently calculated numerical reference results. The upgraded default LangGraph workflow reproduces the existing curated intent-planning scores:

| Planner | Correct tasks | Supported | Rejections |
|---|---:|---:|---:|
| Keyword baseline | 21/40 (52.5%) | 12/30 | 9/10 |
| ML-only | 27/40 (67.5%) | 19/30 | 8/10 |
| Hybrid local | 40/40 (100%) | 30/30 | 10/10 |

These are **small, curated local-planner benchmark results, not live LLM accuracy**. The 12-question challenge improved from 5/12 to 10/12 after targeted rule edits; this is development-set performance. The integration tests exercise the actual LangGraph and LangChain implementations, valid LLM plans through a mocked HTTP transport, malformed responses, invalid schema references, fallback/revalidation, unsafe inputs, tool routing, API uploads and native/graph parity. No live external LLM quality or provider availability is asserted. See [research report](docs/research_report.md), [benchmark results](experiments/results.json) and [interview guide](docs/interview.md).

## Safety and limitations

- The LLM proposes JSON; only trusted, bounded operations are executed.
- The schema validator checks types, real columns, group labels and ranking bounds; tools validate again. SQLite is read-only during query execution and has an authorizer/progress limit.
- The bounded repair loop either revalidates one local plan or abstains. The deterministic reporter does not invent numbers.
- Schema validity does **not** prove semantic correctness; a valid plan can still misunderstand a question. The prototype is not a hardened multi-tenant service. Filters, joins, forecasting, causal inference, multi-step analyses and arbitrary code are out of scope.
- Live provider calls and Docker build were not independently verified in the development environment.

## Repository structure

```text
src/
  data.py              CSV preparation and schema
  planner.py           Offline ML planner, validation, LLM plan interface
  langchain_agents.py  Prompt/model/parser chain and validated analytical tools
  agents.py            LangGraph state graph, fallback and reporting
  tools.py             Read-only SQL and deterministic statistics
  api.py, cli.py       FastAPI and command-line interfaces
  index.html           Interactive dashboard
experiments/           Datasets, benchmark and challenge
tests/                 Regression and agentic integration tests
docs/                  Research report and interview guide
.github/workflows/     Automated tests and evaluation
```

References: [LangChain](https://docs.langchain.com/), [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview), [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine), [SciPy statistical functions](https://docs.scipy.org/doc/scipy/reference/stats.html).
