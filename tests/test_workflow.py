"""Real LangGraph + LangChain integration with mocked model responses."""
import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_openai import ChatOpenAI

from src.agents import analyze, graph
from src.api import app
from src.data import online_retail
from src.planner import Plan
from src.tools import execute_sql

TOTAL = {"intent": "group", "columns": ["sales_amount"], "group": "country", "agg": "sum"}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.frame = online_retail()

    def run_with_model(self, question, *plans):
        responses = [json.dumps(p) if isinstance(p, dict) else p for p in plans]
        model = FakeListChatModel(responses=responses)
        with patch("src.langchain_agents.chat_model", return_value=model):
            return analyze(question, self.frame)

    def test_demo_dataset(self):
        self.assertEqual(self.frame.shape, (3072, 4))
        self.assertAlmostEqual(self.frame.sales_amount.sum(), 58960.79)

    def test_graph_nodes_match_architecture(self):
        nodes = set(graph().get_graph().nodes) - {"__start__", "__end__"}
        self.assertEqual(nodes, {"supervisor", "planner", "validator", "repair", "execute", "report"})

    def test_retail_sql_and_reporting(self):
        result = self.run_with_model("Total sales amount by country", TOTAL)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["tool"], "sql_analysis")
        self.assertEqual({r["category"]: round(r["value"], 2) for r in result["evidence"]["table"]},
                         {"Australia": 358.25, "EIRE": 555.38, "France": 855.86, "Germany": 261.48, "Netherlands": 192.60, "Norway": 1919.14, "United Kingdom": 54818.08})
        self.assertIn("United Kingdom has the highest", result["answer"])
        self.assertEqual(result["evidence"]["chart"]["kind"], "bar")
        self.assertEqual([x["agent"] for x in result["trace"]],
                         ["LangGraph Supervisor", "Planner Agent", "Validator Agent", "Execution Agent", "Reporting Agent"])
        self.assertFalse(result["repaired"])

    def test_real_provider_adapter_at_mocked_http_boundary(self):
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "chatcmpl-test", "object": "chat.completion", "created": 1,
                "model": "test-model", "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(TOTAL)}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            })
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model = ChatOpenAI(api_key="test-only", model="test-model",
                               base_url="https://example.invalid/v1", http_client=client,
                               max_retries=0)
            with patch.dict(os.environ, {"LLM_API_KEY": "test-only"}), \
                 patch("src.langchain_agents.ChatOpenAI", return_value=model):
                r = analyze("Total sales amount by country", self.frame)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["response_format"], {"type": "json_object"})
        human = json.loads(requests[0]["messages"][-1]["content"])
        self.assertEqual(set(human), {"question", "schema"})
        self.assertNotIn("United Kingdom", requests[0]["messages"][-1]["content"])

    def test_repair_uses_llm_then_revalidates(self):
        result = self.run_with_model("Total sales amount by country", {**TOTAL, "columns": ["fake"]}, TOTAL)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["repaired"])
        self.assertEqual([x["agent"] for x in result["trace"]],
                         ["LangGraph Supervisor", "Planner Agent", "Validator Agent", "Repair Agent",
                          "Validator Agent", "Execution Agent", "Reporting Agent"])

    def test_repair_chain_receives_previous_plan_and_validation_error(self):
        from langchain_core.runnables import RunnableLambda
        captured = []
        def model(prompt):
            payload = json.loads(prompt.to_messages()[-1].content)
            captured.append(payload)
            return json.dumps({**TOTAL, "columns": ["fake"]} if len(captured) == 1 else TOTAL)
        with patch("src.langchain_agents.chat_model", return_value=RunnableLambda(model)):
            result = analyze("Total sales amount by country", self.frame)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[1]["previous_plan"]["columns"], ["fake"])
        self.assertIn("exist", captured[1]["validation_error"])

    def test_bad_json_repair(self):
        result = self.run_with_model("Total sales amount by country", "not-json", TOTAL)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["repaired"])

    def test_invalid_repair_abstains(self):
        invalid = {**TOTAL, "columns": ["fake"]}
        with patch("src.agents.execute_plan") as tool:
            r = self.run_with_model("Total sales amount by country", invalid, invalid)
            tool.assert_not_called()
        self.assertEqual(r["status"], "rejected")
        self.assertEqual(sum(t["agent"] == "Repair Agent" for t in r["trace"]), 1)
        self.assertIsNone(r["evidence"])

    def test_pandas_summary(self):
        r = self.run_with_model("Describe sales amount", {"intent": "summary", "columns": ["sales_amount"]})
        self.assertEqual(r["tool"], "pandas_summary")
        self.assertEqual(r["evidence"]["table"][0]["mean"], self.frame.sales_amount.mean())

    def test_scipy_correlation(self):
        r = self.run_with_model("Correlation between quantity and unit price",
                                {"intent": "correlation", "columns": ["quantity", "unit_price"]})
        self.assertEqual(r["tool"], "scipy_correlation")
        self.assertAlmostEqual(r["evidence"]["table"][0]["pearson_r"], self.frame.quantity.corr(self.frame.unit_price))

    def test_count_and_ranking(self):
        r = self.run_with_model("How many records?", {"intent": "count"})
        self.assertEqual(r["evidence"]["table"][0]["row_count"], 3072)
        r = self.run_with_model("Top 3 sales amounts", {"intent": "top", "columns": ["sales_amount"], "limit": 3})
        self.assertEqual([v["sales_amount"] for v in r["evidence"]["table"]], self.frame.sales_amount.nlargest(3).tolist())

    def test_unsafe_requests_bypass_llm(self):
        with patch("src.agents.create_plan") as planner, patch("src.agents.execute_plan") as tool:
            result = analyze("DROP TABLE transactions", self.frame)
            planner.assert_not_called()
            tool.assert_not_called()
        self.assertEqual(result["status"], "rejected")
        self.assertFalse(result["repaired"])

    def test_sql_read_only(self):
        with self.assertRaises(Exception):
            execute_sql(self.frame, "DELETE FROM transactions")

    def test_missing_key_fails_clearly(self):
        with patch.dict(os.environ, {"LLM_API_KEY": ""}):
            result = analyze("Total sales amount by country", self.frame)
        self.assertEqual(result["status"], "rejected")
        self.assertIn("LLM_API_KEY", result["answer"])
        self.assertFalse(result["repaired"])

    def test_api_upload_and_demo(self):
        client = TestClient(app)
        self.assertEqual(client.get("/dataset").json()["rows"], 3072)
        self.assertEqual(client.get("/").status_code, 200)
        fake = FakeListChatModel(responses=[json.dumps(TOTAL)])
        with patch("src.langchain_agents.chat_model", return_value=fake):
            res = client.post("/analyze", json={"question": "Total sales amount by country",
                "csv": "country,sales_amount\nA,10\nA,20\nB,5"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["evidence"]["table"], [{"category":"A","value":30},{"category":"B","value":5}])


if __name__ == "__main__":
    unittest.main()
