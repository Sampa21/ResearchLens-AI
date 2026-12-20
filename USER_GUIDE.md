# ResearchLens AI user guide

Start Ollama and run `.\run.ps1` in PowerShell from the project folder after setup. Open [ResearchLens AI](http://127.0.0.1:8501). On a narrow screen use the upper-left arrow to open navigation.

## Research Workspace

1. Open **Document Library** and upload a searchable PDF or UTF-8 TXT file up to 25 MB. Wait until indexing finishes. Uploads are stored locally. For a scanned PDF, run OCR locally first.
2. Return to **Research Workspace** and check **Active papers**. Remove unrelated files from this selection before asking a question about one study. Changing selection leaves the saved files intact.
3. Choose a task and click **Run research**. Start with Quick Answer. Verified Answer adds an automated review and can take longer or reject a useful answer.

| Task | Steps |
| --- | --- |
| Ask AI | Choose one or more papers. Open **Suggested questions from your selection** and click a question to fill the input, then edit it. Suggestions depend on extracted headings and recurring terms. Short files may have none. |
| Ask several questions | Use explicit questions ending in question marks. Check the planned questions. A partial result keeps supported answers and flags missing ones. |
| Summarise | Select one paper. Concise gives an overview. Detailed adds cited sections and lists topics without clear evidence. Optional focus can emphasise a topic. |
| Research Insights | Choose one active paper. Optionally enter a topic, then run research. Read the authors’ evidence first. The two AI questions explore a possible gap and a follow-up study. Open their numbered passage and check the page before using the idea. |
| Compare Papers | Choose two to four papers. Enter criteria such as contributions and findings or leave the field blank for an overview. Scroll wide tables horizontally. Check methods, units and sample populations before drawing conclusions. |

**Reading Insights** — The app checks quoted wording against the paper. Automated review applies to the excerpts. Suggestions are speculative and filtered for matching terms. A missing topic means the app could not identify a suitable passage. Try Ask AI about the relevant section or inspect the PDF in Document Library. Confirm novelty against other papers yourself.

Open a numbered passage below the answer to check the filename, PDF page and surrounding text. TXT files have no pages. Cited evidence appears before additional context when the app can identify it. A number inside a quotation may belong to the original paper. Automated checks can miss attribution errors. Check the original PDF before using a result.

The newest answer appears first. Expand earlier questions under **Conversation**. For follow-ups keep the same papers selected and repeat the subject when needed. Questions, answers, citations and ratings are saved locally. **Clear chat** hides the conversation across refreshes and clears the current input. It keeps the documents and saved records. To erase one run, open Research history, select the run and choose Remove this record.

To ask about a section, select one paper and use its heading, for example “What does the Methods section explain?” or “What sample size is reported in the Results section?” Numbered subsections are included. Check the original page for two-column layouts, unusual fonts and tables. Heading recognition can miss nonstandard layouts.

## Document Library

Search titles and filenames, then choose **Open document** to scroll through the PDF or read the TXT. **Download original** saves a copy. Use **Select only this document** or pick multiple papers and **Apply selection**, then return to Research Workspace.

**Clear library** unloads the session. Use **Restore saved papers** or restart to bring them back. **Delete permanently** requires confirmation and removes the stored original, index, associated research history and evaluations. Copies outside the app are unaffected. Duplicate content and filenames are blocked. To replace a file, first export evaluations you want to keep.

## Evaluation Dashboard

- **Session activity** lists questions from the current session. Filter by document, mode, task and date. A paired test counts as one question with two runs. Citation checks count automated passes among checked answers.
- **Research history** restores ordinary workspace runs across restarts. Deleting a record leaves its documents intact. A comparison belongs to every participating paper.
- **New evaluation** runs one question on one personal document. Optional expected answers and supporting evidence are for your review only. Compare both modes sequentially on the same input.
- **Saved evaluations** retains custom evaluations and their ratings across restarts. Session activity starts empty in a fresh session.

Select **Inspect a run** to review an answer and its sources. Record your own judgment under **Manual correctness**. Look for the local save confirmation and updated review counts. Unrated runs are excluded from manual counts. Cited references and extra context are labelled separately. Hover over a shortened document name or open Full document names to see the original. Export filtered results as CSV or download the full JSON trace. Both can contain private information.

Expand **Advanced Diagnostics** for retrieval scores, evidence thresholds, individual claim checks, drafts and reviewer feedback. Inside a multi-part trace, citation numbering is local to each part. Use the combined reference list for the displayed answer.

## About & Settings

Review the active model, storage and privacy notes here. Expand **Advanced Settings** in the sidebar on any page to change model, lightweight mode, passage count or context length. Start with three passages and 2048 tokens. Lightweight mode initially selects two passages and requires the 1.5B model installed locally. Larger contexts can increase memory use and response time.

If the model is unavailable, start Ollama, choose an installed model and refresh the connection. For missing evidence, check file selection, preview the original text and ask a narrower question. If indexing fails, check the file is readable and the local embedding model is installed. Use **Retry index** for a failed restore.

Anyone with local app access can read this unencrypted library. Close the app before backing up `.local_library/library.sqlite3`.
