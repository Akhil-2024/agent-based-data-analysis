# Agentic AI System for Automated Data Analysis — Interview guide

## Two-minute explanation

I developed a natural-language analytics system for users who need to understand structured data without writing SQL or Python. The application accepts CSV files and includes the UCI Wine dataset for a reproducible demonstration.

LangGraph manages a shared state containing the question, dataset, proposed plan, trace, result and error. A supervisor checks the request, then the planner creates a structured plan. In LLM mode, LangChain connects a prompt template to an OpenAI-compatible chat model and a strict Pydantic output parser. Without an API key, my TF-IDF and logistic-regression classifier and schema rules create the plan locally.

The validator checks required columns, data types, supported operations and limits. If the LLM produces an invalid plan or is unavailable, LangGraph conditionally routes to one local repair and revalidates. Only validated plans reach a narrow LangChain analytical tool. SQL handles grouped counts, means and row ranking; Pandas, NumPy and SciPy calculate statistical evidence. The reporter is a deterministic LangChain runnable; the model cannot invent the numerical results. A FastAPI dashboard exposes the table, chart, SQL and trace.

My local hybrid planner reproduced 40/40 correct tasks on a small curated benchmark, compared with 21/40 for keyword routing and 27/40 for ML-only intent classification. These are local results, not live LLM accuracy. Automated integration tests cover actual graph execution, LangChain tools, mocked model responses, invalid plans, fallback and safety.

## Example to demonstrate

Run:
```bash
python -m src.cli "Average revenue by region" --csv experiments/demo_sales.csv
```

1. LangGraph accepts the question and invokes the planner.
2. The plan identifies intent group, numeric measure revenue, categorical group region and aggregation mean.
3. The validator confirms both columns and the operation.
4. The LangChain sql_analytics tool compiles a read-only SQLite query.
5. The result shows North 39,666.67, South 48,333.33 and West 59,000.00.
6. The reporter returns the table, chart, SQL, and workflow trace.

With a configured API, repeat using `--mode llm`. Check planner_used=langchain_llm for a successful LLM plan or local_fallback for a repair.

## Questions interviewers may ask

- **Why LangChain?** It provides model adapters, prompt templates, typed output parsing, StructuredTool wrappers and a reporting runnable. The model proposes a plan rather than unrestricted SQL.
- **Why LangGraph?** It represents workflow stages as a StateGraph, shares state between nodes, routes valid plans to tools and invalid LLM plans to one revalidated fallback, and terminates explicitly.
- **Does the LLM choose tools directly?** No. The plan's validated intent determines tool selection. This intentionally constrains tool access.
- **Why use local ML too?** It provides offline operation, an experimental baseline and a fallback when the remote model fails.
- **How do you reduce hallucinations?** Numeric output comes from the supplied dataset, not model guesses. Schema validation and fixed tools reduce hallucination and code-execution risks but do not guarantee correct semantic interpretation.
- **What tests did you run?** Native and graph parity, prompt/schema privacy, actual LangChain adapter with mocked HTTP, schema and malformed-response repair, no unsafe execution, data uploads, statistics and the curated benchmark.
- **How is performance measured?** Supported questions must use the correct intent and match independently calculated evidence; unsupported questions must be rejected. The local benchmark is not a production metric.
- **What remains?** Live provider evaluation, larger independent benchmark, advanced filters/joins, authentication and deployment hardening.

## Resume description

**Agentic AI System for Automated Data Analysis | Python, LangChain, LangGraph, LLMs, SQL, Pandas, SciPy, FastAPI**

- Implemented a stateful agentic analytics workflow with LangGraph and LangChain for structured natural-language planning, validated tool execution and evidence-based reporting.
- Built constrained Text-to-SQL and statistical analysis tools with conditional routing, schema validation and a bounded offline ML fallback.
- Integrated a FastAPI dashboard with charts, analytical evidence and execution traces; evaluated the local planner on a curated 40-question benchmark.

Use claims only after reviewing and reproducing the implementation; no production deployment or live LLM accuracy claim is made.
