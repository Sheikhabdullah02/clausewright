"""Evaluation metrics on hand-checkable inputs, the real dataset and the CLI."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from clausewright.assistant import AssistantConfig, PolicyAssistant
from clausewright.cli import main
from clausewright.evaluation import EvalItem, load_dataset, retrieval_metrics, run_evaluation
from clausewright.ingestion import Chunk
from clausewright.retrieval import BM25Retriever
from tests.test_assistant import CHUNKS
from tests.test_ingestion import ROOT


def c(cid, text):
    return Chunk(f"d:{cid}", "d", "D", "2026/27", "1", "", cid, text, "d.txt")


class TestMetrics(unittest.TestCase):
    def test_precision_recall_mrr_by_hand(self):
        r = BM25Retriever([c("1.1", "late work penalty"), c("1.2", "late"), c("1.3", "resit")])
        items = [EvalItem("a", "x", "late work penalty", "answer", ["d:1.1"], []),   # rank 1
                 EvalItem("b", "x", "late", "answer", ["d:1.1"], [])]               # rank 2
        m = retrieval_metrics(r, items, ks=(1,))
        # a: 1.1 first -> P@1=1, R@1=1, RR=1. b: "late" ranks the shorter 1.2 first -> 0, 0, 1/2.
        self.assertEqual(m["precision@1"], 0.5)
        self.assertEqual(m["recall@1"], 0.5)
        self.assertEqual(m["mrr"], 0.75)

    def test_dataset_is_valid_and_labels_exist(self):
        items = load_dataset(ROOT / "eval" / "questions.jsonl")
        ids = {ch.chunk_id for ch in CHUNKS}
        self.assertGreaterEqual(len(items), 30)
        for it in items:
            self.assertTrue(set(it.relevant) <= ids, it.id)
            self.assertEqual(bool(it.relevant), it.expected == "answer", it.id)

    def test_full_run_uses_identical_questions_for_both_modes(self):
        items = load_dataset(ROOT / "eval" / "questions.jsonl")
        res = run_evaluation(PolicyAssistant(BM25Retriever(CHUNKS), None, AssistantConfig()), items)
        self.assertEqual(res["baseline"]["mode"], "baseline-unavailable")
        self.assertEqual([p["question"] for p in res["rag"]["per_question"]],
                         [it.question for it in items])
        self.assertTrue(0 <= res["rag"]["abstention_accuracy"] <= 1)


class TestCLI(unittest.TestCase):
    def test_ingest_ask_search_compare_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = str(Path(tmp) / "chunks.jsonl")
            for argv in (["ingest", "--store", store],
                         ["ask", "How many resit attempts do I get?", "--store", store, "--show-retrieval"],
                         ["search", "resit", "--store", store],
                         ["compare", "How many resit attempts do I get?", "--store", store, "--llm", "offline"]):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(main(argv), 0, argv)
                self.assertTrue(out.getvalue().strip(), argv)


if __name__ == "__main__":
    unittest.main()
