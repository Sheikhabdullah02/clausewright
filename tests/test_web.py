"""Tests for the local web interface (clausewright.web)."""

import http.client
import json
import threading
import unittest

from clausewright import web
from clausewright.assistant import PolicyAssistant
from clausewright.cli import DEFAULT_DOCS, DEFAULT_STORE, load_store
from clausewright.retrieval import BM25Retriever


def offline_bot() -> PolicyAssistant:
    return PolicyAssistant(BM25Retriever(load_store(DEFAULT_DOCS, DEFAULT_STORE)), None)


class TestHandleAsk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = offline_bot()

    def test_rejects_bad_bodies(self):
        for body in ([1], {"question": 5}, {"q": "x"}, {"question": "resits", "compare": "yes"}, {"question": "   "}):
            status, payload = web.handle_ask(self.bot, body)
            self.assertEqual(status, 400, body)
            self.assertIn("error", payload)

    def test_answer_with_comparison(self):
        status, payload = web.handle_ask(self.bot, {"question": "How many resit attempts do I get?", "compare": True})
        self.assertEqual(status, 200)
        self.assertFalse(payload["rag"]["abstained"])
        self.assertEqual(payload["rag"]["citations"][0]["chunk_id"], "assessment_policy:3.1")
        self.assertEqual(payload["baseline"]["mode"], "baseline-unavailable")

    def test_abstains_on_decision_request(self):
        status, payload = web.handle_ask(self.bot, {"question": "Will my extenuating circumstances claim be approved?"})
        self.assertEqual(status, 200)
        self.assertTrue(payload["rag"]["abstained"])
        self.assertTrue(payload["rag"]["referral"])
        self.assertIsNone(payload["baseline"])

    def test_info(self):
        info = web.build_info(self.bot)
        self.assertFalse(info["llm"])
        self.assertEqual(info["clauses"], len(self.bot.retriever.chunks))
        self.assertEqual(len(info["documents"]), 3)


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = web.make_server(offline_bot(), 0)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body, {"Content-Type": "application/json"} if body is not None else {})
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, r.getheader("Content-Type"), data

    def test_localhost_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_page(self):
        status, ctype, data = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"Policy Assistant", data)
        self.assertNotIn(b"innerHTML", data)  # answers are inserted as text only

    def test_ask_and_errors(self):
        status, _, data = self.request("POST", "/api/ask", json.dumps({"question": "What is the late penalty?"}))
        self.assertEqual(status, 200)
        self.assertIn("rag", json.loads(data))
        self.assertEqual(self.request("POST", "/api/ask", "{bad")[0], 400)
        self.assertEqual(self.request("POST", "/api/ask", "x" * (web.MAX_REQUEST_BYTES + 1))[0], 413)
        self.assertEqual(self.request("GET", "/nope")[0], 404)
        self.assertEqual(self.request("POST", "/nope", "{}")[0], 404)
        self.assertEqual(json.loads(self.request("GET", "/api/info")[2])["clauses"], 17)


if __name__ == "__main__":
    unittest.main()
