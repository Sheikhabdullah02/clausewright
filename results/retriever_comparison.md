# Retriever comparison

The same 34 hand-labelled questions (eval/questions.jsonl), 24 of them answerable, offline with no language model. Reproduce with `python -m clausewright compare-retrievers`.

| Measure | bm25 | vector | hybrid |
|---|---|---|---|
| Right clause ranked first (P@1, 24 questions) | 0.750 | 0.833 | 0.917 |
| Right clause in the top 3 (recall@3, 24) | 0.958 | 0.958 | 1.000 |
| Mean reciprocal rank (24) | 0.851 | 0.896 | 0.958 |
| Answers judged correct (24) | 0.792 | 0.958 | 0.958 |
| Citation precision | 0.591 | 0.565 | 0.587 |
| Answer or decline chosen correctly (34) | 0.912 | 0.941 | 0.912 |
| Wrongly declined | q03, q08 | q12 | q08 |
| Wrongly answered | q26 | q31 | q26, q31 |
