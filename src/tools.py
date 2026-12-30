"""Execution agent primitives: constrained SQL, Pandas and SciPy."""
import sqlite3
import math

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from src.planner import Plan, validate_plan


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if value is pd.NA or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return value


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def execute_sql(frame, sql, params=()):
    # Load the CSV into an isolated SQLite in-memory table; queries are read-only.
    connection = sqlite3.connect(":memory:")
    try:
        frame.to_sql("transactions", connection, index=False)
        connection.execute("PRAGMA query_only=ON")
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
        connection.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
        return clean(pd.read_sql_query(sql, connection, params=params).to_dict("records"))
    finally:
        connection.close()


def run_sql(plan: Plan, frame):
    validate_plan(plan, frame)
    if plan.intent == "count":
        sql = "SELECT COUNT(*) AS row_count FROM transactions"
        return {"table": execute_sql(frame, sql), "sql": sql, "chart": None}
    if plan.intent == "group":
        group = quote(plan.group)
        expr = "COUNT(*)" if plan.agg == "count" else (
            {"sum": "SUM", "mean": "AVG"}[plan.agg] + "(" + quote(plan.columns[0]) + ")"
        )
        sql = f"SELECT {group} AS category, {expr} AS value FROM transactions WHERE {group} IS NOT NULL GROUP BY {group} ORDER BY {group} LIMIT 101"
        table = execute_sql(frame, sql)
        if len(table) > 100:
            raise ValueError("Too many groups to display.")
        chart = {"kind": "bar", "title": f"{plan.agg.title()} by {plan.group}",
                 "labels": [r["category"] for r in table], "values": [r["value"] for r in table]}
        return {"table": table, "sql": sql, "chart": chart}
    if plan.intent != "top":
        raise ValueError("This plan is not a SQL operation.")
    col = quote(plan.columns[0])
    selected = col + (", " + quote(plan.group) if plan.group else "")
    order = "DESC" if plan.descending else "ASC"
    sql = f"SELECT {selected} FROM transactions WHERE {col} IS NOT NULL ORDER BY {col} {order}, rowid ASC LIMIT ?"
    table = execute_sql(frame, sql, (plan.limit,))
    return {"table": table, "sql": sql, "chart": {
        "kind": "bar", "title": f"Ranked {plan.columns[0]}",
        "labels": [str(i + 1) for i in range(len(table))],
        "values": [r[plan.columns[0]] for r in table]}}


def run_pandas(plan: Plan, frame):
    validate_plan(plan, frame)
    if plan.intent != "summary":
        raise ValueError("This plan is not a Pandas summary.")
    name = plan.columns[0]
    values = frame[name].dropna()
    if values.empty:
        raise ValueError("No numeric observations are available.")
    row = clean({"column": name, "count": len(values), "mean": values.mean(),
                 "median": values.median(), "min": values.min(), "max": values.max()})
    return {"table": [row], "sql": None, "chart": None}


def run_scipy(plan: Plan, frame):
    validate_plan(plan, frame)
    if plan.intent != "correlation":
        raise ValueError("This plan is not a SciPy correlation.")
    a, b = plan.columns
    pairs = frame[[a, b]].dropna()
    if len(pairs) < 3 or pairs[a].nunique() < 2 or pairs[b].nunique() < 2:
        raise ValueError("Correlation requires three paired observations and variable columns.")
    r, p = pearsonr(pairs[a], pairs[b])
    # Bound chart points while keeping the calculation on all paired observations.
    sample = pairs.iloc[np.linspace(0, len(pairs) - 1, min(400, len(pairs)), dtype=int)]
    return clean({"table": [{"x": a, "y": b, "pearson_r": r, "p_value": p, "n": len(pairs)}],
                  "sql": None, "chart": {"kind": "scatter", "title": f"{a} vs {b}",
                  "x_label": a, "y_label": b, "x": sample[a].tolist(), "y": sample[b].tolist()}})
