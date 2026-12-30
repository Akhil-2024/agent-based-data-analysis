# Interview walkthrough

**Agentic AI System for Automated Data Analysis | Python, LangChain, LangGraph, LLMs, SQL, Pandas, SciPy, FastAPI**

## Problem

An e-commerce sales manager wants to analyze sales by market without learning SQL or Python. The project lets the manager ask a question in ordinary English and inspect the computed answer.

## Two-minute explanation

I used the real UCI Online Retail dataset from a UK online retailer. For the demonstration I kept 3,072 positive-sale line items from the first day of the data (1 December 2010). The four columns are country, quantity, unit_price and sales_amount. Sales amount is quantity multiplied by unit price in GBP; no transactions are generated. The user can also upload a CSV.

LangGraph manages the complete workflow and shares the question, data, plan, error, evidence and trace between nodes. The LangChain planner sends a prompt and column schema to an LLM, which returns a structured JSON plan.

For example, "Total sales amount by country" produces the group intent, sales_amount as the measure, country as the grouping column and sum as the aggregation. The validator checks that these columns actually exist and that their data types match the operation. If a plan is invalid, the Repair Agent sends the validation error and previous plan to the LLM, revises the plan once and sends it back to the validator.

When validation succeeds, the Execution Agent uses a LangChain tool to perform a constrained read-only SQLite query, a Pandas summary or SciPy correlation. The UK has the highest positive sales amount in this subset (£54,818.08), and the Netherlands the lowest (£192.60), out of £58,960.79 across seven countries. These are line-item totals after exclusions, not profit or full-year net revenue. The Reporting Agent uses a LangChain runnable to explain the calculated evidence; it does not ask the LLM to generate numbers. The FastAPI dashboard displays the answer, table, chart, SQL, plan and agent trace.

Dataset provenance: Chen, D. (2015), [UCI Online Retail](https://doi.org/10.24432/C5BW33), CC BY 4.0. The original workbook is published by UCI; the CSV is a documented subset with one derived sales amount column.

## Questions and answers

- **Why LangChain?** Prompt templates, model adapter, Pydantic structured outputs, analytical tool wrappers and evidence reporting.
- **Why LangGraph?** Shared state, explicit nodes and conditional edges: a valid plan goes to execution; an invalid plan goes to repair and revalidation.
- **Does the LLM write SQL?** No. It proposes structured fields; the validated plan is converted into trusted read-only SQLite queries.
- **What if the LLM gives a wrong column?** The validator rejects it, the repair agent receives the error, and the revised plan is validated again. If it remains invalid, the system reports rejection.
- **Why Pandas and SciPy?** Pandas computes descriptive statistics and SciPy computes Pearson correlation between two numerical columns.
- **Does the reporter use an LLM?** It uses a deterministic LangChain runnable for evidence-based insights, reducing numerical hallucinations.

## Resume description

- Built a LangGraph-based agentic analytics workflow using LangChain LLM planning, schema validation, conditional repair and read-only analytical tools.
- Integrated SQL, Pandas and SciPy analysis with a FastAPI dashboard for evidence-based answers and visualizations.

Live LLM operation requires an API key. Mocked-provider integration tests do not establish live LLM accuracy.
