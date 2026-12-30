"""LangGraph supervisor: planner → validator → repair/revalidate or execute → report."""
from functools import lru_cache
from typing import Any
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langchain_core.exceptions import OutputParserException

from src.langchain_agents import MissingAPIKey, create_plan, repair_plan, execute_plan, reporting_chain
from src.planner import Plan, validate_plan, validate_question


class State(TypedDict, total=False):
    question: str
    frame: Any
    plan: Plan
    error: str
    blocked: bool
    repaired: bool
    evidence: dict
    tool: str
    trace: list
    status: str
    answer: str


def event(state, agent, detail):
    return [*state.get("trace", []), {"agent": agent, "detail": detail}]


def supervisor(state):
    try:
        validate_question(state["question"])
        return {"blocked": False, "trace": event(state, "LangGraph Supervisor", "Input accepted.")}
    except ValueError as exc:
        return {"blocked": True, "error": str(exc),
                "trace": event(state, "LangGraph Supervisor", "Unsafe or unsupported request rejected.")}


def planner(state):
    try:
        plan = create_plan(state["question"], state["frame"])
        return {"plan": plan, "error": "", "trace": event(state, "Planner Agent", f"LangChain proposed {plan.intent}.")}
    except MissingAPIKey as exc:
        return {"error": str(exc), "blocked": True,
                "trace": event(state, "Planner Agent", "LLM API key not configured.")}
    except OutputParserException:
        return {"error": "LLM returned an invalid structured plan.",
                "trace": event(state, "Planner Agent", "Structured output parsing failed.")}
    except Exception:
        return {"error": "LLM could not produce a plan.",
                "trace": event(state, "Planner Agent", "LLM planning failed.")}


def validator(state):
    if state.get("error"):
        return {"trace": event(state, "Validator Agent", "No valid plan to execute.")}
    try:
        validate_plan(state["plan"], state["frame"])
        return {"trace": event(state, "Validator Agent", "Schema, data types and operation validated.")}
    except (ValueError, TypeError) as exc:
        return {"error": str(exc),
                "trace": event(state, "Validator Agent", "Invalid plan: " + str(exc))}


def repair(state):
    # One LLM-based revision, not an alternate local planner.
    try:
        revised = repair_plan(state["question"], state["frame"], state.get("plan"), state["error"])
        return {"plan": revised, "error": "", "repaired": True,
                "trace": event(state, "Repair Agent", "LangChain revised the plan; sending it back to the validator.")}
    except Exception:
        return {"error": "Unable to repair the plan.", "repaired": True,
                "trace": event(state, "Repair Agent", "Revision failed.")}


def execute(state):
    try:
        evidence, name = execute_plan(state["plan"], state["frame"])
        return {"evidence": evidence, "tool": name,
                "trace": event(state, "Execution Agent", f"LangChain tool {name} computed evidence.")}
    except ValueError as exc:
        return {"error": str(exc), "trace": event(state, "Execution Agent", "Analysis could not be completed.")}
    except Exception:
        return {"error": "Analysis could not be completed safely.",
                "trace": event(state, "Execution Agent", "Tool execution failed.")}


def report(state):
    response = reporting_chain.invoke(state)
    detail = "Report generated from computed evidence." if response["status"] == "ok" else "No unsupported result produced."
    return {**response, "trace": event(state, "Reporting Agent", detail)}


def after_supervisor(state):
    return "report" if state.get("blocked") else "planner"


def after_validator(state):
    if not state.get("error"):
        return "execute"
    return "report" if state.get("repaired") or state.get("blocked") else "repair"


@lru_cache(maxsize=1)
def graph():
    workflow = StateGraph(State)
    for name, fn in (("supervisor", supervisor), ("planner", planner), ("validator", validator),
                     ("repair", repair), ("execute", execute), ("report", report)):
        workflow.add_node(name, fn)
    workflow.add_edge(START, "supervisor")
    workflow.add_conditional_edges("supervisor", after_supervisor, {"planner": "planner", "report": "report"})
    workflow.add_edge("planner", "validator")
    workflow.add_conditional_edges("validator", after_validator,
                                   {"execute": "execute", "repair": "repair", "report": "report"})
    workflow.add_edge("repair", "validator")
    workflow.add_edge("execute", "report")
    workflow.add_edge("report", END)
    return workflow.compile()


def analyze(question, frame):
    state = graph().invoke({"question": question, "frame": frame, "trace": [], "repaired": False},
                           config={"recursion_limit": 12})
    return {"question": question, "status": state["status"], "answer": state["answer"],
            "plan": state["plan"].model_dump() if state.get("plan") else None,
            "tool": state.get("tool"), "repaired": state["repaired"],
            "evidence": state.get("evidence") if state["status"] == "ok" else None,
            "trace": state["trace"]}
