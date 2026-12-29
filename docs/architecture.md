# Architecture and workflow

Diagrams are Mermaid; they render on GitHub and in VS Code with a Mermaid
preview extension.

## Components

```mermaid
flowchart LR
    subgraph ingestion.py
        RD[read_document<br/>TXT / PDF / DOCX] --> CD[chunk_document<br/>title, year, sections, clauses]
        CD --> IF[ingest_folder<br/>errors, warnings, de-duplication]
        IF --> ST[(data/chunks.jsonl)]
    end
    subgraph retrieval.py
        TK[tokenize + stem<br/>+ query synonyms] --> BM[BM25Retriever<br/>top-k + diagnostics]
    end
    subgraph llm.py
        LC[LLMClient interface] --> AN[AnthropicLLM<br/>env config]
    end
    subgraph assistant.py
        AC[AbstentionController] --> GEN{generator}
        GEN -->|LLM configured| LG[LLMGenerator]
        GEN -->|offline| EG[ExtractiveGenerator<br/>not a language model]
        LG --> CV[CitationValidator]
        EG --> CV
        CV --> ANS[Answer + citations<br/>or abstention + referral]
        BL[ask_baseline<br/>question only]
    end
    ST --> BM
    BM --> AC
    LG --> LC
    BL --> LC
    ANS --> EV[evaluation.py<br/>metrics + report]
    BL --> EV
    CLI[cli.py] --> IF & BM & ANS & EV
```

`vector.py` (optional) adds two retrievers that return the same hits as BM25:
`VectorRetriever` (LangChain, Chroma, local MiniLM embeddings) and
`HybridRetriever` (BM25 and vector scores, each scaled to its best hit, then
averaged). The evidence checks and citation validation are the same for all
three; the evaluation is in `results/retriever_comparison.md`.

## Question flow (`PolicyAssistant.ask`)

```mermaid
flowchart TD
    Q[Student question] --> V{valid?<br/>non-empty, <= 1000 chars}
    V -- no --> E[ValueError]
    V -- yes --> R[BM25 search: pool of 5, top-k passed on]
    R --> D{asks for a panel decision?}
    D -- yes --> A1[Abstain: programme office]
    D -- no --> S{evidence check<br/>score floor, term coverage,<br/>ambiguity, conflict}
    S -- insufficient --> A2[Abstain: referral by topic]
    S -- sufficient --> G[Generate: LLM with tagged passages<br/>or offline extractive]
    G -- LLM error --> F[Offline extractive fallback, flagged in notes]
    G --> T{INSUFFICIENT_EVIDENCE?}
    F --> C
    T -- yes --> A3[Abstain]
    T -- no --> C[Validate each statement:<br/>marker exists, terms and numbers<br/>appear in cited clause]
    C -- none supported --> A4[Abstain: unverified answer]
    C -- some supported --> OUT[Answer: supported statements,<br/>numbered citations, disclaimer]
```

## Baseline vs RAG

```mermaid
flowchart LR
    Q[Same question] --> B[Baseline: system prompt + question] --> M1[Same LLM] --> CB[Sentences checked against<br/>whole collection for support]
    Q --> RAG[RAG: system prompt + question + retrieved clauses] --> M2[Same LLM] --> CR[CitationValidator]
```
