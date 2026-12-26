"""BM25 retrieval tests, including a hand-calculated score."""

import math
import unittest

from clausewright.ingestion import Chunk, ingest_folder
from clausewright.retrieval import BM25Retriever, stem, tokenize
from tests.test_ingestion import ROOT


def make_chunk(cid: str, text: str, section: str = "") -> Chunk:
    return Chunk(f"d:{cid}", "d", "D", "2026/27", cid.split(".")[0], section, cid, text, "d.txt")


class TestTokenisation(unittest.TestCase):
    def test_word_forms_share_a_stem(self):
        for group in (("penalties", "penalty"), ("submitted", "submitting", "submit"),
                      ("policies", "policy"), ("approved", "approve", "approves"),
                      ("attempts", "attempt"), ("deadlines", "deadline")):
            self.assertEqual(len({stem(w) for w in group}), 1, group)

    def test_stopwords_removed_and_percent_kept(self):
        self.assertEqual(tokenize("What is the cap? 40%"), ["cap", "40%"])


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.chunks = [make_chunk("1.1", "late work is capped"),
                       make_chunk("1.2", "resit attempt allowed once"),
                       make_chunk("1.3", "late late penalty applies to late work")]
        self.r = BM25Retriever(self.chunks)

    def test_hand_calculated_score(self):
        # Recompute BM25 for term "late" in chunk 1.1 by the formula in retrieval.py.
        terms = self.r.docs[0]
        n, dl, avg = 3, len(terms), sum(len(d) for d in self.r.docs) / 3
        df = sum("late" in d for d in self.r.docs)
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        k1, b, tf = 1.5, 0.75, 1
        expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg))
        self.assertAlmostEqual(self.r.score(["late"], 0), expected, places=10)
        self.assertAlmostEqual(self.r.explain("late", 0)["late"]["contribution"], expected)

    def test_correct_ranking(self):
        hits = self.r.search("late penalty", 3)
        self.assertEqual(hits[0].chunk.clause, "1.3")
        self.assertEqual([h.rank for h in hits], list(range(1, len(hits) + 1)))
        self.assertTrue(all(a.score >= b.score for a, b in zip(hits, hits[1:])))

    def test_empty_stopword_and_unknown_queries(self):
        for q in ("", "   ", "what is the", "zebra quantum"):
            self.assertEqual(self.r.search(q), [], q)

    def test_empty_collection(self):
        r = BM25Retriever([])
        self.assertEqual(r.search("late"), [])

    def test_chunks_without_tokens_do_not_divide_by_zero(self):
        r = BM25Retriever([make_chunk("1.1", "the a is")])
        self.assertEqual(r.search("late"), [])

    def test_duplicate_query_terms_do_not_change_scores(self):
        a = [(h.chunk.chunk_id, h.score) for h in self.r.search("late")]
        b = [(h.chunk.chunk_id, h.score) for h in self.r.search("late late late")]
        self.assertEqual(a, b)

    def test_parameters(self):
        self.assertEqual(self.r.search("late", k=1)[0].rank, 1)
        self.assertEqual(len(self.r.search("late", k=1)), 1)
        with self.assertRaises(ValueError):
            self.r.search("late", k=0)
        with self.assertRaises(ValueError):
            BM25Retriever(self.chunks, b=1.5)
        # b=0 disables length normalisation: same tf -> same score regardless of length.
        r0 = BM25Retriever([make_chunk("1.1", "late"), make_chunk("1.2", "late work capped now")], b=0)
        self.assertAlmostEqual(r0.score(["late"], 0), r0.score(["late"], 1))

    def test_synonym_expansion_for_policy_terms(self):
        r = BM25Retriever(ingest_folder(ROOT / "policies").chunks)
        top = r.search("Can I use ChatGPT?", 2)
        self.assertTrue(all(h.chunk.doc_id == "academic_integrity" for h in top))

    def test_diagnostics_fields(self):
        d = self.r.search("resit", 1)[0].diagnostics()
        self.assertEqual(set(d), {"rank", "score", "chunk_id", "document", "clause", "citation", "text"})


if __name__ == "__main__":
    unittest.main()
