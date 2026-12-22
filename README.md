# Agent-Based AI System for Automated Data Analysis

An academic AI/ML project investigating how schema-grounded agents can convert natural-language questions into verifiable analytical operations. The system executes constrained SQL and statistical functions, generates evidence-based reports and visualizations, and abstains when an operation cannot be supported.

## Research objective

Can an intent classifier combined with schema-aware planning and validation improve task execution accuracy over simple keyword routing, without letting a language model generate or execute unrestricted code?

## Architecture

```mermaid
flowchart TD
    Q[Question + dataset] --> P[Planner agent: TF-IDF + logistic regression + rules]
    P --> V[Schema and policy validator]
    V -->|Valid plan| E[SQL or statistical analysis tool]
    V -->|Invalid optional LLM plan| R[Bounded local repair]
    R -->|Revalidated| E
    V -->|Unresolved| A[Abstain with clarification]
    R -->|Unresolved| A
    E --> O[Evidence table + chart + deterministic report]
    O --> T[Execution trace]
```

The default implementation is a native Python state graph. An optional LangGraph adapter implements the same transitions; the optional OpenAI-compatible planner produces a structured JSON plan, never executable SQL or code. The local mode requires no cloud key.

## Public dataset

[UCI Wine Recognition dataset](https://archive.ics.uci.edu/dataset/109/wine), accessed reproducibly using scikit-learn's bundled `load_wine(as_frame=True)`.

- 178 observations, 13 numeric chemical attributes, one categorical cultivar
- Class distribution: 59 / 71 / 48
- No missing values in the source dataset
- The numeric class identifier is converted to a category; it should not be averaged.
- The application also accepts user-supplied CSV datasets (up to 2 MB, 50,000 rows, 80 columns).

## Run locally

Python 3.11 or 3.12 recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.api:app --reload
```

Open http://127.0.0.1:8000 for the interactive dashboard or http://127.0.0.1:8000/docs for the API.

Try:
- Average alcohol by cultivar
- Correlation between alcohol and proline
- Describe magnesium
- Top 5 proline values
- Welch t-test for alcohol by cultivar class_0 and class_1
- Missing values

The analysis page displays the structured plan, SQL (when used), numerical evidence, chart and agent trace. Custom CSVs are processed per request; raw rows are not sent to the optional LLM provider.

### CLI

```bash
python -m src.cli "Average alcohol by cultivar"
python -m src.cli "Correlation between alcohol and proline"
python -m src.cli "Average revenue by region" --csv experiments/demo_sales.csv
```

### Docker

```bash
docker build -t agent-data-lab .
docker run --rm -p 8000:8000 agent-data-lab
```

### Optional LLM / LangGraph

Install `requirements-graph.txt` to use the LangGraph engine. Set `LLM_API_KEY`, `LLM_MODEL` and optionally `LLM_BASE_URL` (an OpenAI-compatible API endpoint) in your environment. Never commit secrets. The remote planner receives the user question and schema names/types/missing-value counts, so do not use sensitive questions or schema names. It does not receive raw dataset rows.

```bash
python -m src.cli "Average alcohol by cultivar" --engine langgraph
python -m src.cli "Average alcohol by cultivar" --mode llm
```

The local path is the verified experimental implementation. Live external LLM calls, the optional LangGraph dependency, Docker builds and browser rendering were not independently tested in the development environment; CI includes a LangGraph smoke test.

## Experiments and evaluation

```bash
python -m unittest discover -s tests -v
python -m experiments.evaluate
python -m experiments.challenge
```

Main benchmark: 30 explicitly supported analytical questions and 10 invalid/unsupported questions. Gold answers were independently computed with Pandas/SciPy; numerical equality uses a tolerance. All modes share the deterministic execution tools and core validation, so the comparison measures planning quality, not statistical-library performance.

| Planner | Correct tasks | Valid tasks | Rejection tasks |
|---|---:|---:|---:|
| Keyword baseline | 21/40 (52.5%) | 12/30 | 9/10 |
| TF-IDF + logistic regression alone | 27/40 (67.5%) | 19/30 | 8/10 |
| Hybrid schema-grounded planner | 40/40 (100%) | 30/30 | 10/10 |

This is a small, manually curated evaluation, not a general-purpose accuracy claim. A difficult 12-question diagnostic challenge achieved 5/12 initially and 10/12 following targeted corrections. That post-correction result is development-set performance, not independent evidence of generalization. See [research report](docs/research_report.md), [raw results](experiments/results.json), [initial challenge](experiments/challenge_initial.json), and [updated challenge](experiments/challenge_results.json).

## Supported operations and safeguards

| Operation | Method |
|---|---|
| Dataset size | SQLite COUNT |
| Grouped count, mean, sum | SQLite aggregate query |
| Grouped median | Pandas groupby |
| Descriptive statistics and distribution | Pandas + NumPy |
| Ranking rows | SQLite ORDER BY with bound LIMIT |
| Linear correlation | SciPy Pearson r |
| Two independent group means | SciPy Welch t-test and confidence interval |
| Dataset profile | Missing values, unique counts, data types |

The system validates column names, types and result bounds. SQL is constructed from a restricted plan; identifiers are quoted, numeric limits parameterized, and SQLite configured with a read-only query policy and authorizer. Reports are generated from tool results, not from free-form LLM claims. The graph is bounded to one repair attempt. This is a research prototype, not a hardened multi-tenant service. Filters, joins, arbitrary Python, time-series prediction and causal inference are outside scope.

## Repository structure

```
src/                  dataset preparation, planner, agents, tools, API, web UI, CLI
experiments/          manual benchmark, ablation, challenge and raw results
tests/                automated tests (including API and safety tests)
docs/                 academic report and interview preparation
Dockerfile            reproducible container recipe
.github/workflows/    test and evaluation CI
```

## References

- [UCI Wine dataset](https://archive.ics.uci.edu/dataset/109/wine)
- [Scikit-learn Wine dataset loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)
- [Scikit-learn TF-IDF vectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [SciPy Welch test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)
