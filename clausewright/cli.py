"""Command-line interface. Run `python -m clausewright --help`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from clausewright.assistant import AssistantConfig, PolicyAssistant
from clausewright.ingestion import DocumentError, ingest_folder, load_chunks, save_chunks
from clausewright.llm import LLMError, make_llm
from clausewright.retrieval import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = ROOT / "policies"
DEFAULT_STORE = ROOT / "data" / "chunks.jsonl"
RETRIEVERS = ("bm25", "vector", "hybrid")

DEMO_QUESTIONS = [
    "What mark do I get if I submit coursework after the deadline?",
    "How many resit attempts do I get?",
    "Can I use ChatGPT in my assignment?",
    "What is the deadline for an extenuating circumstances claim?",
    "What is the penalty?",
    "Will my extenuating circumstances claim be approved?",
    "What time does the library close?",
]


def run_ingest(docs: Path, store: Path) -> int:
    report = ingest_folder(docs)
    save_chunks(report.chunks, store)
    for d in report.documents:
        print(f"  {d['file']}: {d['clauses']} clauses ({d['title']}, {d['year']})")
    for w in report.warnings:
        print(f"  warning: {w}")
    for e in report.errors:
        print(f"  ERROR {e['file']}: {e['error']}")
    print(f"Stored {len(report.chunks)} clauses in {store}")
    return 1 if report.errors else 0


def load_store(docs: Path, store: Path) -> list:
    if not store.exists():
        print(f"No chunk store at {store}; ingesting {docs} first.", file=sys.stderr)
        run_ingest(docs, store)
    return load_chunks(store)


def make_retriever(name: str | None, chunks: list):
    """'bm25' | 'vector' | 'hybrid'; defaults to $RAG_RETRIEVER or 'bm25'."""
    name = (name or os.environ.get("RAG_RETRIEVER") or "bm25").strip().lower()
    if name not in RETRIEVERS:
        raise ValueError(f"unknown retriever '{name}' (use {', '.join(RETRIEVERS)})")
    if name == "bm25":
        return BM25Retriever(chunks)
    try:
        from clausewright.vector import HybridRetriever, VectorRetriever
    except ImportError as exc:
        raise ValueError(f"the {name} retriever needs extra packages: "
                         "pip install -r requirements-vector.txt") from exc
    try:
        vector = VectorRetriever(chunks)
    except Exception as exc:  # the first run downloads the model, which can fail in many ways
        raise ValueError(f"could not load the embedding model: {exc}") from exc
    return vector if name == "vector" else HybridRetriever(BM25Retriever(chunks), vector)


def build_assistant(args) -> PolicyAssistant:
    chunks = load_store(Path(args.docs), Path(args.store))
    retriever = make_retriever(args.retriever, chunks)
    cfg = AssistantConfig(top_k=args.top_k, min_score=retriever.min_score)
    if args.min_score is not None:
        cfg.min_score = args.min_score
    return PolicyAssistant(retriever, make_llm(args.llm), cfg)


def print_answer(ans, show_retrieval: bool) -> None:
    print(f"Mode: {ans.mode}  ({ans.latency_ms:.1f} ms)")
    if ans.abstained:
        print(f"ABSTAINED ({ans.reason})")
    print(ans.render())
    if show_retrieval and ans.retrieval:
        print("\nRetrieved clauses (scores are relevance values, not probabilities):")
        for r in ans.retrieval:
            print(f"  #{r['rank']} score={r['score']:.3f}  {r['citation']}\n      {r['text']}")
        if ans.signals:
            sig = {k: v for k, v in ans.signals.items() if k != "query_terms"}
            print(f"  evidence signals: {sig}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    p = argparse.ArgumentParser(prog="python -m clausewright",
                                description="RAG-based University Academic Policy Assistant")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--docs", default=str(DEFAULT_DOCS), help="policy document folder")
    common.add_argument("--store", default=str(DEFAULT_STORE), help="JSONL chunk store")
    common.add_argument("--llm", choices=["offline", "anthropic", "gemini"], default=None,
                        help="answer generator (default: $RAG_LLM_PROVIDER or offline)")
    common.add_argument("--retriever", choices=RETRIEVERS, default=None,
                        help="clause search (default: $RAG_RETRIEVER or bm25)")
    common.add_argument("--top-k", type=int, default=3)
    common.add_argument("--min-score", type=float, default=None)
    common.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", parents=[common], help="parse policies and (re)write the chunk store")
    for name, help_ in (("ask", "answer a question with RAG"),
                        ("compare", "baseline (no documents) vs RAG for one question"),
                        ("search", "show retrieval diagnostics only")):
        sp = sub.add_parser(name, parents=[common], help=help_)
        sp.add_argument("question")
        sp.add_argument("--json", action="store_true", help="print the full answer as JSON")
        sp.add_argument("--show-retrieval", action="store_true")
    sub.add_parser("chat", parents=[common], help="interactive question loop")
    sub.add_parser("demo", parents=[common], help="run the demo questions")
    ev = sub.add_parser("evaluate", parents=[common], help="run the evaluation dataset")
    ev.add_argument("--dataset", default=str(ROOT / "eval" / "questions.jsonl"))
    ev.add_argument("--out", default=None,
                    help="report folder (default: results, or results/<retriever>)")
    ev.add_argument("--pause", type=float, default=0.0,
                    help="seconds to wait before each model call (free-tier rate limits)")
    cr = sub.add_parser("compare-retrievers", parents=[common],
                        help="measure bm25, vector and hybrid on the evaluation dataset (offline)")
    cr.add_argument("--dataset", default=str(ROOT / "eval" / "questions.jsonl"))
    cr.add_argument("--out", default=str(ROOT / "results"))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    try:
        if args.cmd == "ingest":
            return run_ingest(Path(args.docs), Path(args.store))
        if args.cmd == "evaluate":
            from clausewright.evaluation import run_cli_evaluation
            bot = build_assistant(args)
            label = bot.retriever.label
            out = args.out or (ROOT / "results" if label == "bm25" else ROOT / "results" / label)
            return run_cli_evaluation(bot, Path(args.dataset), Path(out), args.pause)
        if args.cmd == "compare-retrievers":
            from clausewright.evaluation import run_retriever_comparison
            chunks = load_store(Path(args.docs), Path(args.store))
            return run_retriever_comparison([make_retriever(n, chunks) for n in RETRIEVERS],
                                            Path(args.dataset), Path(args.out))
        bot = build_assistant(args)
        if args.cmd == "search":
            hits = bot.retriever.search(args.question, args.top_k)
            if isinstance(bot.retriever, BM25Retriever):
                print(f"Query terms: {bot.retriever.query_terms(args.question)}")
            if not hits:
                print("No clause matched.")
            for h in hits:
                d = h.diagnostics()
                print(f"#{d['rank']} score={d['score']:.3f}  {d['citation']}\n    {d['text']}")
            return 0
        if args.cmd == "ask":
            ans = bot.ask(args.question)
            if args.json:
                print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False))
            else:
                print_answer(ans, args.show_retrieval)
            return 0
        if args.cmd == "compare":
            base, rag = bot.ask_baseline(args.question), bot.ask(args.question)
            if args.json:
                print(json.dumps({"baseline": base.to_dict(), "rag": rag.to_dict()},
                                 indent=2, ensure_ascii=False))
                return 0
            print("=== Baseline (question only, no policy documents) ===")
            print_answer(base, False)
            if base.unsupported_claims:
                print(f"  {len(base.unsupported_claims)} sentence(s) not supported by any policy clause")
            print("\n=== RAG (question + retrieved policy clauses) ===")
            print_answer(rag, args.show_retrieval)
            return 0
        questions = DEMO_QUESTIONS if args.cmd == "demo" else None
        if questions:
            print(f"Generator: {bot.rag_mode}\n")
            for q in questions:
                print(f"Q: {q}")
                print_answer(bot.ask(q), False)
                print("-" * 70)
            return 0
        print(f"Policy assistant ({bot.rag_mode}). Empty line to quit.")
        while True:
            q = input("\nQuestion: ").strip()
            if not q:
                return 0
            try:
                print_answer(bot.ask(q), True)
            except ValueError as exc:
                print(f"Invalid question: {exc}")
    except (DocumentError, LLMError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
