"""Semantic and hybrid retrieval with LangChain, local embeddings and Chroma.

Optional: pip install -r requirements-vector.txt

Clauses are embedded with all-MiniLM-L6-v2 (ONNX, runs on the CPU, no API key;
the model, about 80 MB, is downloaded once) and searched in an in-memory Chroma
collection through LangChain. Both retrievers return the same SearchHit objects
as BM25Retriever, so the evidence checks and citation validation are unchanged.
"""

from __future__ import annotations

import uuid

from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from clausewright.ingestion import Chunk
from clausewright.retrieval import DEFAULT_SYNONYMS, BM25Retriever, SearchHit

# Clauses less similar to the question than this are not evidence. Chosen before
# the evaluation was run and not tuned on it.
MIN_SIMILARITY = 0.3


class MiniLMEmbeddings(Embeddings):
    """LangChain embeddings backed by the local MiniLM model that ships with Chroma."""

    def __init__(self):
        self._model = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class VectorRetriever:
    """Cosine similarity search over clause embeddings."""

    label = "vector"
    min_score = 0.0  # the similarity floor is applied in search()
    synonyms = DEFAULT_SYNONYMS  # used by the assistant's word-coverage check

    def __init__(self, chunks: list[Chunk], embeddings: Embeddings | None = None,
                 min_similarity: float = MIN_SIMILARITY):
        self.chunks = list(chunks)
        self.min_similarity = min_similarity
        self._store = Chroma(collection_name=f"clauses-{uuid.uuid4().hex}",
                             embedding_function=embeddings or MiniLMEmbeddings(),
                             collection_metadata={"hnsw:space": "cosine"},
                             client_settings=Settings(anonymized_telemetry=False))
        if self.chunks:
            self._store.add_documents(
                [Document(page_content=f"{c.section_title} {c.text}".strip(), metadata={"index": i})
                 for i, c in enumerate(self.chunks)])

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        """Top-k clauses at or above the similarity floor, best first."""
        if k < 1:
            raise ValueError("k must be >= 1")
        if not query.strip() or not self.chunks:
            return []
        found = self._store.similarity_search_with_score(query, k=len(self.chunks))
        scored = [(doc.metadata["index"], 1.0 - distance) for doc, distance in found]
        scored = sorted((s for s in scored if s[1] >= self.min_similarity),
                        key=lambda s: (-s[1], s[0]))
        return [SearchHit(self.chunks[i], score, rank)
                for rank, (i, score) in enumerate(scored[:k], 1)]


class HybridRetriever:
    """BM25 and vector search combined. Each method's scores are divided by its
    best score, then averaged, so a clause both methods rank first scores 1.0."""

    label = "hybrid"
    min_score = 0.0  # each method already drops clauses that are not evidence
    synonyms = DEFAULT_SYNONYMS

    def __init__(self, bm25: BM25Retriever, vector: VectorRetriever):
        self.bm25, self.vector = bm25, vector
        self.chunks = bm25.chunks

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        if k < 1:
            raise ValueError("k must be >= 1")
        order = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        totals: dict[str, float] = {}
        for retriever in (self.bm25, self.vector):
            hits = retriever.search(query, max(1, len(self.chunks)))
            for hit in hits:
                cid = hit.chunk.chunk_id
                totals[cid] = totals.get(cid, 0.0) + hit.score / hits[0].score / 2
        best = sorted(totals, key=lambda cid: (-totals[cid], order[cid]))[:k]
        return [SearchHit(self.chunks[order[cid]], totals[cid], rank)
                for rank, cid in enumerate(best, 1)]
