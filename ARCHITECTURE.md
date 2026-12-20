# ResearchLens AI architecture

The application runs in a single Streamlit process with a local Ollama service. SQLite persists research data. Model weights and the Python environment are installed separately.

## From upload to retrieval

1. **Ingestion** — [app.py](app.py) accepts files in Document Library. [document_processor.py](document_processor.py) extracts PDF text page by page or decodes TXT, normalises text and creates overlapping chunks with source metadata.
2. **Persistence** — [document_store.py](document_store.py) stores original bytes, metadata, chunks and vectors in SQLite. The application restores the FAISS index from saved vectors and can regenerate an invalid cache from the original file.
3. **Selection** — The workspace passes the selected filenames to [workflow.py](workflow.py). [requests_plan.py](requests_plan.py) splits explicit multi-part requests. Each part is processed independently, and the combined answer maps local source numbers to a shared reference list.
4. **Search** — [retrieval.py](retrieval.py) encodes queries with all-MiniLM-L6-v2 and combines FAISS similarity with lexical signals. [evidence.py](evidence.py) assesses available evidence and can retry retrieval. A high similarity score alone cannot validate an answer.

## Answer routes

| Route | Implementation |
| --- | --- |
| Question | [llm.py](llm.py) sends bounded prompts to local Ollama. [answer_fit.py](answer_fit.py), [facts.py](facts.py) and [signals.py](signals.py) support matching and recovery from source evidence. |
| Summary | [summary.py](summary.py) selects section candidates. The workflow checks the overview and can fall back to exact excerpts. |
| Comparison | [comparison.py](comparison.py) and the request planner organise criteria and search papers independently. Results are combined with source-specific citations. |
| Insights | [insights.py](insights.py) ranks statements with topic retrieval, summary evidence and wording cues. It anchors generated questions to a finding or limitation. Suggestions are speculative and screened for format, matching terms and numbers. |

## Verification and evaluation

[verification.py](verification.py) checks citation associations and claim support using text checks and a local natural language inference model, `cross-encoder/nli-MiniLM2-L6-H768`. Exact summary excerpts are checked against their original passages. Verified Answer can add a structured model review with at most one revision. A missing or rejected answer can produce a partial response or abstention.

[evaluation_ui.py](evaluation_ui.py) handles history, evaluation runs, filters, ratings and exports. Session activity is separate from stored records. A user rating evaluates correctness independently of the model review.

## Operational boundaries

- Uploaded documents are untrusted evidence. Inspect original passages before relying on generated content.
- The default store is `.local_library/library.sqlite3`. Tests isolate it with `RESEARCHLENS_HOME`.
- [evaluate.py](evaluate.py) runs synthetic examples through the local models. Its JSONL output is separate from dashboard records.
- A standalone instruction such as “Cite the source.” can be interpreted as another question. This may produce a partial status even when the main answer includes a citation.
- The release includes application tests and synthetic samples. Historical experiment logs, archive integrity checks and third-party papers remain outside the distribution.
