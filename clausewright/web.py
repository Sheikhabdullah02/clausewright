"""Local web interface. Run `python -m clausewright.web` (opens http://127.0.0.1:8502 by default).

Standard library only. Binds to 127.0.0.1, stores nothing, and inserts every answer into the
page as text (never as HTML). The answer generator follows the CLI: offline unless
RAG_LLM_PROVIDER (and that provider's API key) is set in the environment.
"""

from __future__ import annotations

import argparse
import http.server
import json
import logging
import sys
import webbrowser
from pathlib import Path

from clausewright.cli import (DEFAULT_DOCS, DEFAULT_STORE, DEMO_QUESTIONS, RETRIEVERS,
                              load_store, make_retriever)
from clausewright.assistant import AssistantConfig, PolicyAssistant
from clausewright.llm import LLMError, make_llm

PAGE = Path(__file__).with_name("web_page.html")
MAX_REQUEST_BYTES = 10_000
log = logging.getLogger(__name__)


def build_info(bot: PolicyAssistant) -> dict:
    docs: dict[str, dict] = {}
    for c in bot.retriever.chunks:
        d = docs.setdefault(c.doc_id, {"title": c.doc_title, "year": c.year, "clauses": 0})
        d["clauses"] += 1
    return {"rag_mode": bot.rag_mode, "retriever": bot.retriever.label, "llm": bot.llm is not None,
            "documents": list(docs.values()),
            "clauses": len(bot.retriever.chunks), "examples": DEMO_QUESTIONS,
            "max_question_chars": bot.cfg.max_question_chars}


def handle_ask(bot: PolicyAssistant, data: object) -> tuple[int, dict]:
    """Validate a request body and answer it. Returns (HTTP status, JSON payload)."""
    if not isinstance(data, dict) or not isinstance(data.get("question"), str):
        return 400, {"error": "Send a JSON object with a text 'question'."}
    compare = data.get("compare", False)
    if not isinstance(compare, bool):
        return 400, {"error": "'compare' must be true or false."}
    try:
        rag = bot.ask(data["question"])
        base = bot.ask_baseline(data["question"]) if compare else None
    except ValueError as exc:
        return 400, {"error": str(exc)}
    except LLMError as exc:  # fallback is on by default, so this is rare
        return 502, {"error": f"The language model failed: {exc}"}
    return 200, {"rag": rag.to_dict(), "baseline": base.to_dict() if base else None}


def make_server(bot: PolicyAssistant, port: int = 8502) -> http.server.HTTPServer:
    page = PAGE.read_bytes()
    info = json.dumps(build_info(bot), ensure_ascii=False).encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "script-src 'self' 'unsafe-inline'; img-src 'self' data:")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._send(200, info, "application/json; charset=utf-8")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/ask":
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._json(411, {"error": "Content-Length required"})
            if not 0 < length <= MAX_REQUEST_BYTES:
                return self._json(413, {"error": f"Request must be 1 to {MAX_REQUEST_BYTES} bytes."})
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._json(400, {"error": "The request was not valid JSON."})
            try:
                self._json(*handle_ask(bot, data))
            except Exception:  # never leak a traceback to the page
                log.exception("unexpected error answering a question")
                self._json(500, {"error": "Unexpected error; details are in the terminal window."})

        def log_message(self, format: str, *args) -> None:  # no per-request logging (questions stay private)
            pass

    return http.server.HTTPServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m clausewright.web", description="Policy assistant web page")
    p.add_argument("--port", type=int, default=8502)
    p.add_argument("--docs", default=str(DEFAULT_DOCS))
    p.add_argument("--store", default=str(DEFAULT_STORE))
    p.add_argument("--llm", choices=["offline", "anthropic", "gemini"], default=None,
                   help="answer generator (default: $RAG_LLM_PROVIDER or offline)")
    p.add_argument("--retriever", choices=RETRIEVERS, default=None,
                   help="clause search (default: $RAG_RETRIEVER or bm25)")
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        llm = make_llm(args.llm)
    except (LLMError, ImportError) as exc:
        print(f"Language model not available ({exc}); using offline mode.", file=sys.stderr)
        llm = None
    chunks = load_store(Path(args.docs), Path(args.store))
    try:
        retriever = make_retriever(args.retriever, chunks)
    except ValueError as exc:
        print(f"Search not available ({exc}); using BM25 keyword search.", file=sys.stderr)
        retriever = make_retriever("bm25", chunks)
    bot = PolicyAssistant(retriever, llm, AssistantConfig(min_score=retriever.min_score))
    try:
        server = make_server(bot, args.port)
    except OSError:  # port in use: take any free one
        server = make_server(bot, 0)
        print(f"Port {args.port} is in use, so another free port was chosen.")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Policy assistant: {url}  ({bot.rag_mode}, {retriever.label} search; Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
