"""FastAPI dashboard and analysis endpoint."""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agents import analyze
from src.data import online_retail, load_csv, schema

app = FastAPI(title="Agentic AI System for Automated Data Analysis", version="3.2.0")


class Request(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    csv: str | None = Field(default=None, max_length=2_000_000)


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/dataset")
def dataset():
    frame = online_retail()
    return {"name": "UCI Online Retail (real sales line items)", "rows": len(frame), "schema": schema(frame),
            "records": frame.to_dict("records"), "llm_configured": bool(os.getenv("LLM_API_KEY"))}


@app.post("/analyze")
def endpoint(req: Request):
    try:
        return analyze(req.question, load_csv(req.csv) if req.csv is not None else online_retail())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
