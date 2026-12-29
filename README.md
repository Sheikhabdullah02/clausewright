# Clausewright: a RAG assistant that cites its sources

Ask a question about a set of policy documents and get an answer in which every sentence points to its clause. If the documents don't settle the question, it says so and tells you who to ask.

![An answer with numbered links to the clauses it came from](docs/screenshot.png)

Read the [case study](https://sheikhabdullah-dev.github.io/work/clausewright/).

## How well it works

Measured on 34 questions I labelled by hand, running offline without a language model:

| Measure | Result |
|---|---|
| Right clause in the top 3 results | 96% |
| Answers judged correct | 79% |
| Correct choice between answering and declining | 91% |
| Statements without support | 0 |

It wrongly declined two questions and answered one that it should have declined. The [evaluation report](results/eval_report.md) lists every question.

## Three ways to search

BM25 keyword search is the default. Two more options use [LangChain](https://python.langchain.com/) with a Chroma vector database and local embeddings (all-MiniLM-L6-v2, no API key):

- `vector`: finds clauses by meaning.
- `hybrid`: averages the keyword and vector scores, each scaled to its own best hit.

The same 34 questions, offline, with only the search method changed:

| Measure | BM25 | Vector | Hybrid |
|---|---|---|---|
| Right clause ranked first (24 answerable) | 75% | 83% | 92% |
| Right clause in the top 3 (recall) | 96% | 96% | 100% |
| Answers judged correct (24 answerable) | 79% | 96% | 96% |
| Citation precision | 59% | 57% | 59% |
| Correct choice between answering and declining (34) | 91% | 94% | 91% |

Hybrid ranks better and answers more questions correctly than BM25, but it is not better at everything: it also answers "What is the penalty?", which is too vague and should be declined. This is a small set of 17 clauses and 34 questions, so treat the differences as indications. The [comparison report](results/retriever_comparison.md) lists the questions each method got wrong.

```bash
pip install -r requirements.txt -r requirements-vector.txt
```

```bash
python -m clausewright.web --retriever hybrid --open
```

The first run downloads the embedding model (about 80 MB). Setting `RAG_RETRIEVER` to `vector` or `hybrid` does the same as `--retriever`. To reproduce the table:

```bash
python -m clausewright compare-retrievers
```

## Run it

You need Python 3.10 or later. On Windows, double-click `run.bat`. On a Mac, double-click `run.command`. Or use a terminal:

```bash
pip install -r requirements.txt
```

```bash
python -m clausewright.web --open
```

It quotes the policy text by default. To have a language model write the answers, set `RAG_LLM_PROVIDER` to `gemini` or `anthropic` and provide that service's API key as an environment variable. Gemini was tested live. Anthropic was tested only with a stand-in.

## How it works

1. **Split** PDF, Word and text policies into numbered clauses.
2. **Search** them with BM25, a keyword ranking method, or with vector or hybrid search.
3. **Answer** from the best clauses only.
4. **Check** each statement against the clause it cites, and decline if the evidence is weak.

The [architecture notes](docs/architecture.md) have diagrams. To run the 92 tests (the vector tests are skipped without `requirements-vector.txt`):

```bash
python -m unittest discover -s tests -t .
```

## Limits

The policies in this repository are invented examples, not any real institution's rules. Keyword search can miss a question that uses very different words. Vector search finds more of these, but the check that an answer's words appear in the clauses is still keyword based. Answers are guidance, not official decisions.

Built with AI assistance.
