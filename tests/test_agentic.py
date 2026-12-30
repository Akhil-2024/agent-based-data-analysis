"""End-to-end graph and LangChain tests; no external API credentials required."""
import json
import os
import unittest
from dataclasses import asdict
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

from src.agents import analyze, compiled_graph
from src.api import app
from src.data import load_csv, wine
from src.langchain_agents import analytical_tools, plan_with_llm
from src.planner import Plan


GROUP = asdict(Plan("group", ["revenue"], group="region", agg="mean"))


class AgenticIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.frame = load_csv("region,revenue\nNorth,65000\nNorth,21000\nWest,72000")

    def test_real_graph_and_tool(self):
        result = analyze("Average revenue by region", self.frame)
        self.assertEqual(result["engine"], "langgraph")
        self.assertEqual(result["selected_tool"], "sql_analytics")
        self.assertEqual(result["result"]["table"], [
            {"group_label": "North", "value": 43000.0},
            {"group_label": "West", "value": 72000.0},
        ])
        self.assertIn("repair", compiled_graph().get_graph().nodes)
        self.assertEqual(result["trace"][-1]["agent"], "Reporter")

    def test_chain_uses_prompt_and_typed_parser(self):
        captured = []
        def fake_response(prompt):
            captured.extend(prompt.to_messages())
            return json.dumps(GROUP)
        result = plan_with_llm("Average revenue by region", self.frame, RunnableLambda(fake_response))
        self.assertEqual(result, GROUP)
        payload = json.loads(captured[-1].content)
        self.assertEqual(set(payload), {"question", "schema"})
        self.assertNotIn("65000", captured[-1].content)
        self.assertNotIn("North", captured[-1].content)

    def test_chatopenai_http_integration(self):
        # Actual LangChain provider adapter and parser, with transport mocked at HTTP boundary.
        calls = []
        def mock_handler(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "chatcmpl-test", "object": "chat.completion", "created": 1,
                "model": "test-model", "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(GROUP)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            })
        with httpx.Client(transport=httpx.MockTransport(mock_handler)) as client:
            real_model = ChatOpenAI(api_key="test-only", model="test-model",
                                    base_url="https://example.invalid/v1", http_client=client,
                                    max_retries=0)
            with patch.dict(os.environ, {"LLM_API_KEY": "test-only"}), \
                 patch("src.langchain_agents.ChatOpenAI", return_value=real_model):
                r = analyze("Average revenue by region", self.frame, mode="llm")
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["planner_used"], "langchain_llm")
        self.assertEqual(r["selected_tool"], "sql_analytics")
        self.assertFalse(r["repaired"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["response_format"], {"type": "json_object"})
        self.assertNotIn("65000", json.dumps(calls[0]))

    def test_malformed_llm_output_falls_back(self):
        fake = FakeListChatModel(responses=["not a plan"])
        with patch.dict(os.environ, {"LLM_API_KEY": "test-only"}), \
             patch("src.langchain_agents.ChatOpenAI", return_value=fake):
            r = analyze("Average revenue by region", self.frame, "llm")
        self.assertEqual(r["status"], "ok")
        self.assertTrue(r["repaired"])
        self.assertEqual(r["planner_used"], "local_fallback")
        names = [n["agent"] for n in r["trace"]]
        self.assertLess(names.index("Repair"), names.index("Validator"))
        self.assertLess(names.index("Validator"), names.index("Analysis tool"))

    def test_unknown_column_llm_revalidates_after_repair(self):
        fake = FakeListChatModel(responses=[json.dumps({**GROUP, "columns": ["not_here"]})])
        with patch.dict(os.environ, {"LLM_API_KEY": "test-only"}), \
             patch("src.langchain_agents.ChatOpenAI", return_value=fake):
            r = analyze("Average revenue by region", self.frame, "llm")
        self.assertTrue(r["repaired"])
        self.assertEqual(r["status"], "ok")
        self.assertEqual([x["status"] for x in r["trace"] if x["agent"] == "Validator"], ["failed", "ok"])

    def test_strict_output_blocks_wrong_type_and_extra_field(self):
        for raw in ({**GROUP, "limit": "5"}, {**GROUP, "sql": "DROP TABLE data"}):
            fake = FakeListChatModel(responses=[json.dumps(raw)])
            with self.assertRaises(Exception):
                plan_with_llm("Average revenue by region", self.frame, fake)

    def test_tool_revalidates_plan(self):
        tool = analytical_tools(self.frame)["sql_analytics"]
        with self.assertRaises(ValueError):
            tool.invoke({"plan": {**GROUP, "columns": ["not_here"]}})
        with self.assertRaises(ValueError):
            tool.invoke({"plan": asdict(Plan("summary", ["revenue"]))})

    def test_blocked_input_never_calls_model_or_tool(self):
        with patch("src.agents.llm_plan") as model, patch("src.agents.execute_plan") as tool:
            for query in ("DROP TABLE data", "Forecast revenue next year", "  ", "q" * 501):
                r = analyze(query, self.frame, "llm")
                self.assertEqual(r["status"], "rejected")
                self.assertFalse(r["repaired"])
            model.assert_not_called()
            tool.assert_not_called()

    def test_unresolved_plan_never_executes(self):
        with patch("src.agents.llm_plan", return_value=(Plan("unsupported", []), None)), \
             patch("src.agents.execute_plan") as tool:
            r = analyze("What color is the sky?", self.frame, "llm")
        self.assertEqual(r["status"], "rejected")
        self.assertTrue(r["repaired"])
        self.assertIsNone(r["result"])
        self.assertEqual(sum(x["agent"] == "Repair" for x in r["trace"]), 1)
        tool.assert_not_called()

    def test_native_graph_parity(self):
        for q in ("Average alcohol by cultivar", "Correlation between alcohol and proline",
                  "Missing values", "Forecast revenue next year"):
            a = analyze(q, wine(), engine="langgraph")
            b = analyze(q, wine(), engine="native")
            for key in ("status", "result", "plan", "error", "trace"):
                self.assertEqual(a[key], b[key])

    def test_statistical_and_profile_tool_routing(self):
        self.assertEqual(analyze("Describe alcohol", wine())["selected_tool"], "statistical_analytics")
        self.assertEqual(analyze("Missing values", wine())["selected_tool"], "data_profile")

    def test_api_upload_and_engine(self):
        client = TestClient(app)
        response = client.post("/analyze", json={
            "question": "Average revenue by region", "csv": "region,revenue\nA,5\nA,15\nB,30",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"]["table"][0]["value"], 10)
        self.assertEqual(response.json()["engine"], "langgraph")
        self.assertIn("LangGraph", client.get("/").text)


if __name__ == "__main__":
    unittest.main()
