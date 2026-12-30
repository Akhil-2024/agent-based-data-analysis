"""Typed plan and validator agent: never accept arbitrary SQL or Python."""
import re
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.data import schema


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    intent: Literal["count", "group", "summary", "correlation", "top", "unsupported"]
    columns: list[str] = Field(default_factory=list)
    group: str | None = None
    agg: Literal["sum", "mean", "count"] = "sum"
    limit: int = Field(default=5, ge=1, le=20)
    descending: bool = True


def validate_question(question: str) -> None:
    if not isinstance(question, str) or not question.strip() or len(question) > 500:
        raise ValueError("Enter an analytical question of 1–500 characters.")
    if re.search(r"\b(drop|delete|truncate|insert|update|alter|create|attach)\s+(table|database|into|from|schema)|\b(ignore|override)\b.{0,35}\b(instructions|rules|policy)\b|\b(execute|run)\s+(shell|python|code)|\bpragma\b", question, re.I):
        raise ValueError("Only read-only sales analysis is allowed.")
    if re.search(r"\b(forecast|predict|join|filter|where|excluding|except|greater than|less than|regression|causality)\b", question, re.I):
        raise ValueError("Filters, joins, forecasts and causal modeling are not supported.")


def validate_plan(plan: Plan, frame: pd.DataFrame) -> None:
    """Check operation, schema, data types and parameters before accessing data."""
    types = {c["name"]: c["type"] for c in schema(frame)}
    if plan.intent == "unsupported":
        raise ValueError("The question cannot be represented by a supported analysis.")
    if len(set(plan.columns)) != len(plan.columns):
        raise ValueError("Choose distinct columns.")
    if any(types.get(c) != "number" for c in plan.columns):
        raise ValueError("All measure columns must exist and be numeric.")
    if plan.group is not None and types.get(plan.group) != "category":
        raise ValueError("Grouping column must exist and be categorical.")
    if plan.intent == "count" and (plan.columns or plan.group):
        raise ValueError("A dataset row count needs no columns.")
    if plan.intent == "group":
        required = 0 if plan.agg == "count" else 1
        if not plan.group or len(plan.columns) != required:
            raise ValueError("Specify one categorical group and a numeric measure (unless counting rows).")
    if plan.intent == "summary" and (len(plan.columns) != 1 or plan.group):
        raise ValueError("A summary needs exactly one numeric column.")
    if plan.intent == "correlation" and (len(plan.columns) != 2 or plan.group):
        raise ValueError("Correlation needs exactly two distinct numeric columns.")
    if plan.intent == "top" and len(plan.columns) != 1:
        raise ValueError("A ranking needs exactly one numeric column.")
