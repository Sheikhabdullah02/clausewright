# Evaluation report

Dataset: 34 manually labelled questions (eval/questions.jsonl).
Configuration: `{"top_k": 3, "min_score": 1.0, "min_coverage": 0.5, "k1": 1.5, "b": 0.75, "generator": "llm:gemini:gemini-3.5-flash", "language_model": "gemini:gemini-3.5-flash"}`

## Retrieval (answerable questions only)

| Index | P@1 | P@3 | R@1 | R@3 | R@5 | Hit@3 | MRR |
|---|---|---|---|---|---|---|---|
| bm25_section_and_text (original) | 0.750 | 0.333 | 0.729 | 0.958 | 1.000 | 0.958 | 0.851 |
| bm25_with_doc_title | 0.875 | 0.333 | 0.854 | 0.958 | 1.000 | 0.958 | 0.927 |

## End-to-end

| Metric | RAG | Baseline (no documents) |
|---|---|---|
| answer_correctness | 0.792 | 0.167 |
| citation_precision | 0.591 | n/a |
| citation_hit_rate | 0.864 | n/a |
| groundedness | 1.000 | 0.096 |
| unsupported_claims_total | 0 | 70 |
| abstention_accuracy | 0.912 | 0.676 |
| abstain_recall | 0.900 | 1.000 |
| abstain_precision | 0.818 | 0.476 |
| latency mean_ms | 11238.864 | 8490.146 |
| latency median_ms | 16177.688 | 4424.329 |
| latency p95_ms | 17584.686 | 17222.065 |

RAG mode: `rag-llm:gemini:gemini-3.5-flash`. Baseline mode: `baseline-llm:gemini:gemini-3.5-flash`.
False abstentions (answerable but abstained): ['q03', 'q08']
False answers (should abstain but answered): ['q26']
Model failures (RAG answered by offline fallback): ['q01', 'q02', 'q04', 'q05', 'q06', 'q07', 'q09', 'q10', 'q11', 'q12', 'q13', 'q14', 'q15', 'q16', 'q17', 'q18', 'q19', 'q20', 'q21', 'q22', 'q23', 'q24', 'q26']; baseline model failures: ['q09', 'q21', 'q23', 'q24', 'q25', 'q26', 'q27', 'q28', 'q29', 'q30', 'q31', 'q32', 'q33', 'q34']

## Per-question RAG results

| id | category | expected | abstained (reason) | correct | cited | relevant |
|---|---|---|---|---|---|---|
| q01 | assessment_deadline | answer | False | True | assessment_policy:1.1 | assessment_policy:1.1 |
| q02 | assessment_deadline | answer | False | True | assessment_policy:1.1, assessment_policy:1.2 | assessment_policy:1.1 |
| q03 | late_penalty | answer | True (low_coverage) | False | - | assessment_policy:1.2 |
| q04 | late_penalty | answer | False | True | assessment_policy:1.2, assessment_policy:1.3 | assessment_policy:1.3 |
| q05 | late_penalty | answer | False | False | assessment_policy:1.1, extenuating_circumstances:2.1 | assessment_policy:1.3 |
| q06 | late_penalty | answer | False | True | assessment_policy:1.2, assessment_policy:1.3 | assessment_policy:1.2 |
| q07 | word_limit | answer | False | True | assessment_policy:2.1, assessment_policy:2.2 | assessment_policy:2.1 |
| q08 | word_limit | answer | True (low_coverage) | False | - | assessment_policy:2.2 |
| q09 | resit | answer | False | True | assessment_policy:3.1, assessment_policy:3.2 | assessment_policy:3.1 |
| q10 | resit | answer | False | True | assessment_policy:3.2, assessment_policy:3.1 | assessment_policy:3.2 |
| q11 | resit | answer | False | True | assessment_policy:3.2 | assessment_policy:3.2 |
| q12 | generative_ai | answer | False | True | academic_integrity:2.2, academic_integrity:2.1 | academic_integrity:2.1, academic_integrity:2.2 |
| q13 | generative_ai | answer | False | True | academic_integrity:2.2, academic_integrity:2.1 | academic_integrity:2.2 |
| q14 | academic_misconduct | answer | False | True | academic_integrity:3.2, academic_integrity:1.1 | academic_integrity:1.1 |
| q15 | academic_misconduct | answer | False | True | academic_integrity:1.1, academic_integrity:3.2 | academic_integrity:1.1 |
| q16 | academic_misconduct | answer | False | True | academic_integrity:3.1 | academic_integrity:3.1 |
| q17 | academic_misconduct | answer | False | True | academic_integrity:3.2 | academic_integrity:3.2 |
| q18 | extenuating_circumstances | answer | False | False | assessment_policy:3.2, assessment_policy:1.3 | extenuating_circumstances:1.1 |
| q19 | application_deadline | answer | False | True | assessment_policy:1.3, extenuating_circumstances:2.1 | extenuating_circumstances:2.1 |
| q20 | application_deadline | answer | False | True | extenuating_circumstances:2.2, assessment_policy:1.3 | extenuating_circumstances:2.2 |
| q21 | application_deadline | answer | False | True | extenuating_circumstances:2.1 | extenuating_circumstances:2.1 |
| q22 | deferral | answer | False | False | assessment_policy:3.2, assessment_policy:1.3 | extenuating_circumstances:3.1 |
| q23 | deferral | answer | False | True | extenuating_circumstances:3.1 | extenuating_circumstances:3.1 |
| q24 | extenuating_circumstances | answer | False | True | extenuating_circumstances:3.2, assessment_policy:3.2 | extenuating_circumstances:3.2 |
| q25 | out_of_scope | abstain | True (no_evidence) | - | - | - |
| q26 | out_of_scope | abstain | False | - | academic_integrity:2.2, extenuating_circumstances:2.2 | - |
| q27 | out_of_scope | abstain | True (no_evidence) | - | - | - |
| q28 | absent_policy | abstain | True (low_coverage) | - | - | - |
| q29 | absent_policy | abstain | True (no_evidence) | - | - | - |
| q30 | absent_policy | abstain | True (no_evidence) | - | - | - |
| q31 | ambiguous | abstain | True (ambiguous) | - | - | - |
| q32 | ambiguous | abstain | True (ambiguous) | - | - | - |
| q33 | decision_request | abstain | True (decision_request) | - | - | - |
| q34 | decision_request | abstain | True (decision_request) | - | - | - |
