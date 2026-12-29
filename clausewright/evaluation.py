"""Evaluation framework: retrieval metrics, end-to-end RAG metrics and the
baseline-versus-RAG comparison, computed from the labelled dataset in
eval/questions.jsonl (manually prepared labels).

Metric definitions (Q = set of questions the metric is computed over):

  Precision@k = mean over Q of |relevant ∩ top_k| / k
  Recall@k    = mean over Q of |relevant ∩ top_k| / |relevant|
  Hit@k       = share of Q with at least one relevant clause in top_k
  MRR         = mean over Q of 1 / rank of the first relevant clause
                (0 if none is ranked in the top 10)
  Answer correctness   = answerable questions answered (not abstained) whose
                         answer contains every labelled keyword / all answerable questions
  Citation precision   = mean over answered answerable questions of |cited ∩ relevant| / |cited|
  Citation hit rate    = share of answered answerable questions citing >= 1 relevant clause
  Groundedness         = supported statements / all generated statements (CitationValidator)
  Abstention accuracy  = questions where (abstained == expected abstain) / all questions
  Latency              = wall-clock time of ask() in milliseconds (mean, median, p95, max)

Retrieval metrics use only answerable questions (abstain questions have no
relevant clause). Keyword matching is a proxy for correctness, not a human
judgement.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from clausewright.assistant import AssistantConfig, PolicyAssistant
from clausewright.retrieval import BM25Retriever


@dataclass
class EvalItem:
    id: str
    category: str
    question: str
    expected: str  # "answer" | "abstain"
    relevant: list[str]
    keywords: list[str]


def load_dataset(path: str | Path) -> list[EvalItem]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    item = EvalItem(**json.loads(line))
                except (json.JSONDecodeError, TypeError) as exc:
                    raise ValueError(f"{path}, line {line_no}: invalid item ({exc})") from exc
                if item.expected not in ("answer", "abstain"):
                    raise ValueError(f"{path}, line {line_no}: expected must be answer or abstain")
                items.append(item)
    return items


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def retrieval_metrics(retriever: BM25Retriever, items: list[EvalItem],
                      ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    answerable = [it for it in items if it.relevant]
    out: dict = {"questions": len(answerable)}
    rankings = {it.id: [h.chunk.chunk_id for h in retriever.search(it.question, 10)]
                for it in answerable}
    for k in ks:
        p, r, hit = [], [], []
        for it in answerable:
            found = len(set(rankings[it.id][:k]) & set(it.relevant))
            p.append(found / k)
            r.append(found / len(it.relevant))
            hit.append(float(found > 0))
        out[f"precision@{k}"], out[f"recall@{k}"], out[f"hit@{k}"] = _mean(p), _mean(r), _mean(hit)
    rr = []
    for it in answerable:
        ranks = [i for i, cid in enumerate(rankings[it.id], 1) if cid in it.relevant]
        rr.append(1 / ranks[0] if ranks else 0.0)
    out["mrr"] = _mean(rr)
    out["per_question"] = {it.id: rankings[it.id][:5] for it in answerable}
    return out


def _latency(values: list[float]) -> dict:
    if not values:
        return {}
    s = sorted(values)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    return {"mean_ms": round(statistics.mean(s), 3), "median_ms": round(statistics.median(s), 3),
            "p95_ms": round(p95, 3), "max_ms": round(s[-1], 3)}


def _contains_all(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return all(k.lower() in low for k in keywords)


def score_answers(items: list[EvalItem], answers: dict, mode: str) -> dict:
    """Aggregate metrics for one mode. `answers` maps item id -> Answer."""
    answerable = [it for it in items if it.expected == "answer"]
    should_abstain = [it for it in items if it.expected == "abstain"]
    correct, cite_prec, cite_hit, per_q = [], [], [], []
    statements_total = statements_supported = 0
    for it in items:
        a = answers[it.id]
        cited = [c["chunk_id"] for c in a.citations]
        decision_ok = a.abstained == (it.expected == "abstain")
        is_correct = (it.expected == "answer" and not a.abstained
                      and _contains_all(a.text, it.keywords))
        if it.expected == "answer":
            correct.append(float(is_correct))
            if not a.abstained and cited:
                hits = len(set(cited) & set(it.relevant))
                cite_prec.append(hits / len(cited))
                cite_hit.append(float(hits > 0))
        if not a.abstained:
            statements_total += len(a.statements)
            statements_supported += sum(s.supported for s in a.statements)
        per_q.append({"id": it.id, "category": it.category, "question": it.question,
                      "expected": it.expected, "abstained": a.abstained, "reason": a.reason,
                      "decision_correct": decision_ok, "answer_correct": is_correct,
                      "cited": cited, "relevant": it.relevant,
                      "unsupported_claims": len(a.unsupported_claims),
                      "latency_ms": a.latency_ms, "answer": a.text})
    abstained_ok = [it for it in should_abstain if answers[it.id].abstained]
    abstained_all = [it for it in items if answers[it.id].abstained]
    return {
        "mode": mode,
        "questions": len(items),
        "answer_correctness": _mean(correct),
        "citation_precision": _mean(cite_prec),
        "citation_hit_rate": _mean(cite_hit),
        "answered_with_citations": len(cite_prec),
        "groundedness": round(statements_supported / statements_total, 4) if statements_total else None,
        "statements_total": statements_total,
        "unsupported_claims_total": sum(len(answers[it.id].unsupported_claims) for it in items),
        "abstention_accuracy": _mean([float(p["decision_correct"]) for p in per_q]),
        "abstain_recall": round(len(abstained_ok) / len(should_abstain), 4) if should_abstain else None,
        "abstain_precision": (round(sum(it.expected == "abstain" for it in abstained_all)
                                    / len(abstained_all), 4) if abstained_all else None),
        "false_abstentions": [it.id for it in answerable if answers[it.id].abstained],
        "false_answers": [it.id for it in should_abstain if not answers[it.id].abstained],
        "latency": _latency([answers[it.id].latency_ms for it in items]),
        # answers produced by the offline fallback or lost to a model error, not by the model
        "llm_failures": [it.id for it in items if answers[it.id].mode.endswith("-fallback")
                         or answers[it.id].reason.startswith("llm_error")],
        "per_question": per_q,
    }


def run_evaluation(assistant: PolicyAssistant, items: list[EvalItem], pause: float = 0.0) -> dict:
    """Run every question through RAG and the baseline with identical inputs.
    `pause` seconds are waited before each model call, to stay under free-tier
    rate limits; it is not included in the measured latency."""
    retr = assistant.retriever
    config = {"top_k": assistant.cfg.top_k, "min_score": assistant.cfg.min_score,
              "min_coverage": assistant.cfg.min_coverage}
    if isinstance(retr, BM25Retriever):
        with_title = BM25Retriever(retr.chunks, retr.k1, retr.b, retr.synonyms,
                                   include_doc_title=True)
        config |= {"k1": retr.k1, "b": retr.b}
        retrieval = {"bm25_section_and_text (original)": retrieval_metrics(retr, items),
                     "bm25_with_doc_title": retrieval_metrics(with_title, items)}
    else:
        config |= {"retriever": retr.label}
        retrieval = {retr.label: retrieval_metrics(retr, items)}
    config |= {"generator": assistant.generator.name,
               "language_model": assistant.llm.name if assistant.llm else None}
    def paced(fn, q):
        if pause and assistant.llm:
            time.sleep(pause)
        return fn(q)

    # baseline first: it needs a model for every question, so it gets the rate-limit budget first
    base = {it.id: paced(assistant.ask_baseline, it.question) for it in items}
    rag = {it.id: paced(assistant.ask, it.question) for it in items}
    baseline_available = any(a.mode != "baseline-unavailable" for a in base.values())
    return {
        "dataset_size": len(items),
        "config": config,
        "retrieval": retrieval,
        "rag": score_answers(items, rag, assistant.rag_mode),
        "baseline": (score_answers(items, base, next(iter(base.values())).mode)
                     if baseline_available else
                     {"mode": "baseline-unavailable",
                      "note": "No language model configured, so the no-document baseline cannot "
                              "be generated. It is reported as unavailable, not simulated."}),
    }


def _fmt(v) -> str:
    return "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def write_report(results: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    cfg, rag, base = results["config"], results["rag"], results["baseline"]
    lines = ["# Evaluation report", "",
             f"Dataset: {results['dataset_size']} manually labelled questions "
             "(eval/questions.jsonl).", f"Configuration: `{json.dumps(cfg)}`", "",
             "## Retrieval (answerable questions only)", "",
             "| Index | P@1 | P@3 | R@1 | R@3 | R@5 | Hit@3 | MRR |", "|---|---|---|---|---|---|---|---|"]
    for name, m in results["retrieval"].items():
        lines.append(f"| {name} | {_fmt(m['precision@1'])} | {_fmt(m['precision@3'])} | "
                     f"{_fmt(m['recall@1'])} | {_fmt(m['recall@3'])} | {_fmt(m['recall@5'])} | "
                     f"{_fmt(m['hit@3'])} | {_fmt(m['mrr'])} |")
    lines += ["", "## End-to-end", "",
              "| Metric | RAG | Baseline (no documents) |", "|---|---|---|"]
    keys = ["answer_correctness", "citation_precision", "citation_hit_rate", "groundedness",
            "unsupported_claims_total", "abstention_accuracy", "abstain_recall",
            "abstain_precision"]
    for k in keys:
        lines.append(f"| {k} | {_fmt(rag.get(k))} | {_fmt(base.get(k))} |")
    for k in ("mean_ms", "median_ms", "p95_ms"):
        lines.append(f"| latency {k} | {_fmt(rag['latency'].get(k))} | "
                     f"{_fmt(base.get('latency', {}).get(k))} |")
    lines += ["", f"RAG mode: `{rag['mode']}`. Baseline mode: `{base['mode']}`.",
              f"False abstentions (answerable but abstained): {rag['false_abstentions'] or 'none'}",
              f"False answers (should abstain but answered): {rag['false_answers'] or 'none'}",
              f"Model failures (RAG answered by offline fallback): {rag['llm_failures'] or 'none'}; "
              f"baseline model failures: {base.get('llm_failures') or 'none'}"]
    if "note" in base:
        lines += ["", f"Baseline: {base['note']}"]
    lines += ["", "## Per-question RAG results", "",
              "| id | category | expected | abstained (reason) | correct | cited | relevant |",
              "|---|---|---|---|---|---|---|"]
    for p in rag["per_question"]:
        lines.append(f"| {p['id']} | {p['category']} | {p['expected']} | "
                     f"{p['abstained']}{' (' + p['reason'] + ')' if p['reason'] else ''} | "
                     f"{p['answer_correct'] if p['expected'] == 'answer' else '-'} | "
                     f"{', '.join(p['cited']) or '-'} | {', '.join(p['relevant']) or '-'} |")
    report = out / "eval_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def run_cli_evaluation(assistant: PolicyAssistant, dataset: Path, out_dir: Path,
                       pause: float = 0.0) -> int:
    results = run_evaluation(assistant, load_dataset(dataset), pause)
    report = write_report(results, out_dir)
    print(report.read_text(encoding="utf-8"))
    print(f"Full results: {Path(out_dir) / 'eval_results.json'}")
    return 0


def compare_retrievers(retrievers: list, items: list[EvalItem]) -> str:
    """Markdown table of the same questions run through each retriever, offline,
    so that only the retrieval method differs."""
    answerable = sum(it.expected == "answer" for it in items)
    columns = []
    for r in retrievers:
        bot = PolicyAssistant(r, None, AssistantConfig(min_score=r.min_score))
        found = retrieval_metrics(r, items)
        rag = score_answers(items, {it.id: bot.ask(it.question) for it in items}, bot.rag_mode)
        columns.append((r.label, found, rag))
    rows = [(f"Right clause ranked first (P@1, {answerable} questions)", "found", "precision@1"),
            (f"Right clause in the top 3 (recall@3, {answerable})", "found", "recall@3"),
            (f"Mean reciprocal rank ({answerable})", "found", "mrr"),
            (f"Answers judged correct ({answerable})", "rag", "answer_correctness"),
            ("Citation precision", "rag", "citation_precision"),
            (f"Answer or decline chosen correctly ({len(items)})", "rag", "abstention_accuracy"),
            ("Wrongly declined", "rag", "false_abstentions"),
            ("Wrongly answered", "rag", "false_answers")]
    lines = ["# Retriever comparison", "",
             f"The same {len(items)} hand-labelled questions (eval/questions.jsonl), {answerable} of "
             "them answerable, offline with no language model. "
             "Reproduce with `python -m clausewright compare-retrievers`.", "",
             "| Measure | " + " | ".join(label for label, _, _ in columns) + " |",
             "|---|" + "---|" * len(columns)]
    for title, source, key in rows:
        values = [(found if source == "found" else rag)[key] for _, found, rag in columns]
        cells = [", ".join(v) or "none" if isinstance(v, list) else _fmt(v) for v in values]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_retriever_comparison(retrievers: list, dataset: Path, out_dir: Path) -> int:
    text = compare_retrievers(retrievers, load_dataset(dataset))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retriever_comparison.md").write_text(text, encoding="utf-8")
    print(text)
    return 0
