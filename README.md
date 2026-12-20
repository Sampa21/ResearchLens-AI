# ResearchLens AI

**A local research assistant for reading, comparing and checking research papers.**

ResearchLens AI lets you ask questions about selected PDFs and text files, then open the passages behind each answer. It combines retrieval-augmented generation (RAG) with local language models, page-level citations and a persistent document library. No API key or hosted database is required.

[Quick start](#quick-start) · [User guide](USER_GUIDE.md) · [Architecture](ARCHITECTURE.md) · [Testing](#testing) · [Privacy](#privacy-and-storage)

## What you can do

| Task | How it works |
| --- | --- |
| Ask AI | Ask about a section or submit several questions together. Supported parts can be returned when other parts lack evidence. |
| Summarise | Choose a concise overview or a detailed breakdown by topic and section. |
| Compare Papers | Select two to four papers and specify criteria. Each paper is searched separately so you can inspect the evidence side by side. |
| Research Insights | Explore the motivation, contributions, findings and limitations of one study. AI-generated follow-up questions appear separately from author statements. |

Use the **Evaluation Dashboard** to inspect previous answers, run a question in both modes, add reference answers, rate correctness and export results.

## Quick start

Use Windows PowerShell with 64-bit Python and [Ollama](https://ollama.com/download/windows) installed. Python 3.14 was used for release testing. Setup requires internet access to install dependencies and download local model weights.

1. Open PowerShell in the project folder and start Ollama.
2. Run the following commands. Skip the first command if the model already appears in `ollama list`.

```powershell
ollama pull qwen2.5:3b
.\setup.ps1
.\run.ps1
```

3. Open [ResearchLens AI](http://127.0.0.1:8501). Press **Ctrl+C** in PowerShell to stop the app.

Setup creates a virtual environment, installs pinned dependencies, prepares the embedding and verification models, runs the tests and checks the local Ollama service. On subsequent launches, run only `.\run.ps1`.

<details>
<summary>Using the smaller model</summary>

```powershell
ollama pull qwen2.5:1.5b
.\setup.ps1 -Model qwen2.5:1.5b
.\run.ps1
```

Open **Advanced Settings** in the sidebar and select lightweight mode. The smaller model reduces resource demand and can struggle with complex instructions or structured output. Hardware requirements depend on context size, document length and available memory.
</details>

## Try a first question

1. In **Document Library**, upload [sample_data/Metrics.txt](sample_data/Metrics.txt). The included samples are synthetic teaching examples.
2. In **Research Workspace**, choose **Ask AI**, select the file and ask **How is F1 defined?**
3. Open the numbered source. The expected evidence reads “F1 is the harmonic mean of precision and recall.”
4. Ask **Which GPU was used for training?** The sample gives no GPU details. A grounded response should acknowledge the missing information.

For a research PDF, check the page number and surrounding passage before quoting an answer. TXT sources have no page numbers.

## How answers are checked

```mermaid
flowchart LR
    A[PDF or TXT] --> B[Extract and chunk]
    B --> C[MiniLM embeddings]
    C --> D[(Local SQLite library)]
    D --> E[FAISS and keyword retrieval]
    Q[Question and selected papers] --> E
    E --> F[Qwen or source excerpts]
    F --> G[Citation and claim checks]
    G --> H[Quick Answer]
    G --> I[Verified Answer review]
    I --> J[Accept, revise once or abstain]
```

**Quick Answer** checks citations and support for factual claims. **Verified Answer** adds a local model review and may attempt one revision. Both modes can return incomplete answers or decline a request. Additional review takes time and does not guarantee better accuracy.

Search similarity measures how closely a passage matches a query. A citation check assesses support in that passage. Neither establishes whether the answer is complete or scientifically correct. The dashboard keeps manual correctness ratings separate from automated checks.

## Privacy and storage

Document processing and inference run locally. Streamlit binds to `127.0.0.1:8501` and calls Ollama at `127.0.0.1:11434`.

- The default SQLite file, `.local_library/library.sqlite3`, stores documents, extracted passages, embeddings, research history and evaluations. Close the app before backing it up.
- The library is unencrypted and intended for one trusted local user. Protect the folder and exported traces like the original documents.
- **Clear chat** hides conversations. **Clear library** unloads documents for the session. Permanent document deletion also removes associated local records.
- Downloaded models, private documents, databases and generated results are excluded from the release. Review staged changes before sharing a modified copy.

## Testing

Run the regression suite from the project root after setup.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

For a live check with Ollama, run the first three synthetic cases in both modes.

```powershell
.\.venv\Scripts\python.exe evaluate.py --limit 3
```

The command appends local records to `evaluation/results.jsonl`. Automated tests use controlled inputs and mocked responses where appropriate. Passing them does not measure accuracy on unfamiliar papers.

## Limitations

- Scanned PDFs require external OCR. Tables, equations and multi-column layouts may extract out of order.
- English-language section cues and retrieval can miss relevant material. Quoted text can be accurate yet irrelevant.
- Comparisons require compatible definitions, units and experimental conditions. Check these in the original studies.
- Research Insights proposes questions from a single paper. Establishing a research gap requires a broader literature review.

See the [user guide](USER_GUIDE.md) for troubleshooting and the [architecture notes](ARCHITECTURE.md) for the implementation.

## Development

Built with Python, Streamlit, PyPDF, Sentence Transformers, FAISS CPU, SQLite, Ollama, Pydantic and pandas. Development included AI-assisted coding and testing. Model weights are downloaded separately and remain subject to their respective terms.
