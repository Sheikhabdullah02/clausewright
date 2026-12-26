"""RAG-based University Academic Policy Assistant.

Pipeline: ingestion -> structure-aware chunking -> BM25 retrieval -> grounded
answer generation (LLM or offline extractive) -> citation validation ->
abstention -> evaluation.
"""

__version__ = "2.0.0"
