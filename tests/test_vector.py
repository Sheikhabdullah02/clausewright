"""Tests for the vector and hybrid retrievers, and for choosing a retriever."""

import importlib.util
import sys
import unittest
from unittest import mock

from clausewright.assistant import AssistantConfig, PolicyAssistant
from clausewright.cli import DEFAULT_DOCS, ROOT, make_retriever
from clausewright.evaluation import compare_retrievers, load_dataset
from clausewright.ingestion import Chunk, ingest_folder
from clausewright.retrieval import BM25Retriever

HAS_VECTOR = importlib.util.find_spec("langchain_chroma") is not None
if HAS_VECTOR:
    from langchain_core.embeddings import Embeddings

    from clausewright.vector import HybridRetriever, VectorRetriever


def chunk(cid: str, text: str) -> Chunk:
    return Chunk(f"d:{cid}", "d", "D", "2026/27", "1", "", cid, text, "d.txt")


class TestChoosingARetriever(unittest.TestCase):
    def test_bm25_is_the_default(self):
        with mock.patch.dict("os.environ", clear=True):
            self.assertIsInstance(make_retriever(None, []), BM25Retriever)

    def test_unknown_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown retriever"):
            make_retriever("faiss", [])

    def test_environment_variable_is_read(self):
        with mock.patch.dict("os.environ", {"RAG_RETRIEVER": "nope"}):
            with self.assertRaisesRegex(ValueError, "nope"):
                make_retriever(None, [])

    def test_missing_packages_are_explained(self):
        with mock.patch.dict(sys.modules, {"clausewright.vector": None}):
            with self.assertRaisesRegex(ValueError, "requirements-vector.txt"):
                make_retriever("hybrid", [])

    def test_comparison_table(self):
        chunks = ingest_folder(DEFAULT_DOCS).chunks
        table = compare_retrievers([BM25Retriever(chunks)],
                                   load_dataset(ROOT / "eval" / "questions.jsonl"))
        self.assertIn("| Measure | bm25 |", table)
        self.assertIn("34", table)


@unittest.skipUnless(HAS_VECTOR, "requirements-vector.txt is not installed")
class TestVectorAndHybrid(unittest.TestCase):
    """Uses a tiny stand-in embedding so that the scores are known in advance."""

    def setUp(self):
        class WordCounts(Embeddings):
            words = ("late", "resit", "word")

            def embed_documents(self, texts):
                return [[float(t.lower().split().count(w)) for w in self.words] + [0.01]
                        for t in texts]

            def embed_query(self, text):
                return self.embed_documents([text])[0]

        self.chunks = [chunk("1.1", "late late work"), chunk("1.2", "resit allowed"),
                       chunk("1.3", "late resit")]
        self.vector = VectorRetriever(self.chunks, embeddings=WordCounts())
        self.hybrid = HybridRetriever(BM25Retriever(self.chunks), self.vector)

    def test_vector_ranks_by_similarity_and_drops_weak_clauses(self):
        hits = self.vector.search("late", 3)
        self.assertEqual([h.chunk.clause for h in hits], ["1.1", "1.3"])
        self.assertEqual([h.rank for h in hits], [1, 2])
        self.assertAlmostEqual(hits[0].score, 1.0, places=3)
        self.assertAlmostEqual(hits[1].score, 0.707, places=2)

    def test_hybrid_combines_both_scores(self):
        hits = self.hybrid.search("late", 3)
        self.assertEqual([h.chunk.clause for h in hits], ["1.1", "1.3"])
        self.assertAlmostEqual(hits[0].score, 1.0, places=3)
        self.assertLess(hits[1].score, hits[0].score)

    def test_empty_queries_and_bad_k(self):
        for retriever in (self.vector, self.hybrid):
            self.assertEqual(retriever.search("   "), [])
            self.assertEqual(retriever.search("zebra"), [])
            self.assertEqual(len(retriever.search("late", 1)), 1)
            with self.assertRaises(ValueError):
                retriever.search("late", 0)

    def test_empty_collection(self):
        empty = VectorRetriever([], embeddings=self.vector._store.embeddings)
        self.assertEqual(empty.search("late"), [])
        self.assertEqual(HybridRetriever(BM25Retriever([]), empty).search("late"), [])


@unittest.skipUnless(HAS_VECTOR, "requirements-vector.txt is not installed")
class TestRealModel(unittest.TestCase):
    """The local embedding model on the sample policies (downloaded on first use)."""

    @classmethod
    def setUpClass(cls):
        cls.chunks = ingest_folder(DEFAULT_DOCS).chunks

    def test_answers_cite_the_right_clause(self):
        for name in ("vector", "hybrid"):
            retriever = make_retriever(name, self.chunks)
            bot = PolicyAssistant(retriever, config=AssistantConfig(min_score=retriever.min_score))
            answer = bot.ask("How many resit attempts am I allowed?")
            self.assertFalse(answer.abstained, name)
            cited = [c["chunk_id"] for c in answer.citations]
            self.assertIn("assessment_policy:3.1", cited, name)
            self.assertTrue(bot.ask("What time does the library close?").abstained, name)


if __name__ == "__main__":
    unittest.main()
