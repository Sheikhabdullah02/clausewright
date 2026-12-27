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
2. **Search** them with BM25, a keyword ranking method.
3. **Answer** from the best clauses only.
4. **Check** each statement against the clause it cites, and decline if the evidence is weak.

The [architecture notes](docs/architecture.md) have diagrams. To run the 82 tests:

```bash
python -m unittest discover -s tests -t .
```

## Limits

The policies in this repository are invented examples, not any real institution's rules. Keyword search can miss a question that uses very different words. Answers are guidance, not official decisions.

Built with AI assistance.
