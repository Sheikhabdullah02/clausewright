"""BM25 keyword retrieval, implemented from scratch (no search library).

Okapi BM25 score of chunk D for query Q:

    score(D, Q) = sum over distinct terms t in Q of
                  IDF(t) * tf(t, D) * (k1 + 1) / (tf(t, D) + k1 * (1 - b + b * |D| / avgdl))

    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

N is the number of chunks, df(t) the number of chunks containing t, |D| the
chunk length in tokens and avgdl the mean chunk length. This IDF variant
(as used by Lucene) is always positive, so a very common term can never
reduce a score. Scores are relevance values for ranking only: they are not
probabilities and are not comparable across different collections.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from clausewright.ingestion import Chunk

STOPWORDS = frozenset("""
a about after all also am an and any are as at be been before being but by can could
did do does doing for from get got had has have how i if in into is it its me might
more most much my no of on or our please should so some such than that the their them
then there these they this those to too under up very was we were what when where
which while who whom why will with would you your many
""".split())

# Domain synonyms used for query expansion only (never applied to documents).
# Each maps a word students use to the term the policies use. Kept small and
# explicit; extend it in AssistantConfig if a new policy uses other wording.
DEFAULT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "chatgpt": ("generative", "ai"),
    "gpt": ("generative", "ai"),
    "copilot": ("generative", "ai"),
    "genai": ("generative", "ai"),
    "retake": ("resit",),
    "reassessment": ("resit",),
    "mitigating": ("extenuating",),
    "essay": ("assignment",),
    "cheating": ("misconduct",),
}

_TOKEN_RE = re.compile(r"[a-z0-9]+%?")
_DOUBLE_OK = ("ll", "ss", "zz", "ff")


def stem(word: str) -> str:
    """Light suffix-stripping stemmer for English policy text.

    Maps common inflections to one form, e.g. penalties/penalty -> penalty,
    submitted/submitting/submit -> submit, approved/approves/approve -> approv.
    It is deliberately simple (no dictionary) and does not unify derivations
    such as submission/submit.
    """
    w = word
    if len(w) <= 3 or w[0].isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ied") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ing") and len(w) - 3 >= 3:
        w = _undouble(w[:-3])
    elif w.endswith("ed") and len(w) - 2 >= 3:
        w = _undouble(w[:-2])
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def _undouble(w: str) -> str:
    if len(w) >= 2 and w[-1] == w[-2] and w[-1] not in "aeiou" and w[-2:] not in _DOUBLE_OK:
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Lower-case, split on non-alphanumerics (keeping '40%'), drop stopwords, stem."""
    words = _TOKEN_RE.findall(text.lower().replace("’", "'"))
    return [stem(w) for w in words if w not in STOPWORDS]


def expand_query(terms: list[str], synonyms: dict[str, tuple[str, ...]] | None = None) -> list[str]:
    """Append stemmed synonym expansions, keeping the original terms."""
    synonyms = DEFAULT_SYNONYMS if synonyms is None else synonyms
    table = {stem(k): [stem(v) for v in vs] for k, vs in synonyms.items()}
    out = list(terms)
    for t in terms:
        out.extend(v for v in table.get(t, ()) if v not in out)
    return out


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    rank: int

    def diagnostics(self) -> dict:
        return {"rank": self.rank, "score": round(self.score, 4), "chunk_id": self.chunk.chunk_id,
                "document": self.chunk.doc_title, "clause": self.chunk.clause,
                "citation": self.chunk.citation(), "text": self.chunk.text}


class BM25Retriever:
    """Okapi BM25 over clause chunks. Each chunk is indexed as its section title
    plus clause text, so a clause also matches its heading's terms."""

    label = "bm25"
    min_score = 1.0  # default evidence floor on the top hit's raw score

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75,
                 synonyms: dict[str, tuple[str, ...]] | None = None,
                 include_doc_title: bool = False):
        """include_doc_title=False keeps the original indexing (section title +
        clause text). True also indexes the document title, so a query naming a
        policy ('extenuating circumstances') favours that policy's clauses; the
        evaluation reports both settings."""
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.synonyms = DEFAULT_SYNONYMS if synonyms is None else synonyms
        self.include_doc_title = include_doc_title
        self.docs = [tokenize(f"{c.doc_title if include_doc_title else ''} "
                              f"{c.section_title} {c.text}") for c in self.chunks]
        self.doc_len = [len(d) for d in self.docs]
        self.n = len(self.docs)
        total = sum(self.doc_len)
        # Guard: an empty collection, or chunks with no indexable tokens, must not divide by zero.
        self.avg_len = total / self.n if self.n and total else 1.0
        self.term_freqs = [Counter(d) for d in self.docs]
        self.doc_freq = Counter(term for d in self.docs for term in set(d))
        self.idf = {t: self._idf(df) for t, df in self.doc_freq.items()}

    def _idf(self, df: int) -> float:
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def query_terms(self, query: str) -> list[str]:
        """Distinct, stemmed, synonym-expanded query terms. Repeating a word in a
        query does not change the score (query term frequency is ignored)."""
        return list(dict.fromkeys(expand_query(tokenize(query), self.synonyms)))

    def term_score(self, term: str, i: int) -> float:
        tf = self.term_freqs[i].get(term, 0)
        if tf == 0:
            return 0.0
        norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
        return self.idf[term] * tf * (self.k1 + 1) / norm

    def score(self, query_terms: list[str], i: int) -> float:
        return sum(self.term_score(t, i) for t in dict.fromkeys(query_terms))

    def explain(self, query: str, i: int) -> dict[str, dict]:
        """Per-term tf, df, idf and contribution for chunk i (diagnostics)."""
        return {t: {"tf": self.term_freqs[i].get(t, 0), "df": self.doc_freq.get(t, 0),
                    "idf": self.idf.get(t, 0.0), "contribution": self.term_score(t, i)}
                for t in self.query_terms(query)}

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        """Top-k chunks with a positive score, best first. Ties keep corpus order,
        so results are deterministic. Empty, stopword-only or unknown-term
        queries and an empty collection all return []."""
        if k < 1:
            raise ValueError("k must be >= 1")
        terms = self.query_terms(query)
        if not terms or not self.n:
            return []
        scored = [(i, self.score(terms, i)) for i in range(self.n)]
        scored = [s for s in scored if s[1] > 0]
        scored.sort(key=lambda s: (-s[1], s[0]))
        return [SearchHit(self.chunks[i], s, rank) for rank, (i, s) in enumerate(scored[:k], 1)]
