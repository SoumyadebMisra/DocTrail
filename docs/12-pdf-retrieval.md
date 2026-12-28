# PDF retrieval and asynchronous indexing

DocTrail accepts text-native PDFs in folder and ZIP imports and through the file browser's Add file and Replace file actions. The original PDF bytes stay in the saved snapshot. Extracted text and embeddings can be rebuilt from those bytes. The preview shows one page of extracted text at a time. A citation points to the saved version, file, page, and line range. Version comparison reports file changes and compares PDF text page by page.

PyMuPDF extracts selectable text. PDFs with no selectable text need OCR before upload. Encrypted PDFs are rejected. Existing project upload limits apply to the PDF bytes. Extraction allows up to 300 pages and 2 MiB of extracted UTF-8 text per PDF. The existing snapshot index limit is 2,000 passages.

## How retrieval works

- PDF chunking works one page at a time. It tries paragraph boundaries, then sentence boundaries, then word windows. Each passage has at most 100 words with up to 20 words of overlap. Keeping chunks on one page gives every citation a precise page.
- Search in any snapshot combines up to 30 MiniLM candidates and up to 30 SQLite FTS5 BM25 candidates. MiniLM helps find paraphrases. BM25 helps pin down literal identifiers and terms. Reciprocal rank fusion favors passages ranked highly by either channel, with extra weight when both find the same passage. Up to three passages per snapshot go to answer generation.
- Markdown and text use fixed 256-token windows with 32 tokens of overlap. Mixed snapshots use hybrid ranking across all passages so they compete on the same scale.

## How async indexing works

FastAPI awaits storage, indexing, retrieval, and answer generation. Supabase and provider SDK calls remain synchronous inside worker threads. PyMuPDF has a dedicated worker so parsing runs serially, and CPU embeddings run off the event loop. The indexer groups passages by length and encodes up to 128 at a time with one MiniLM batch in flight. Grouping similar lengths reduces the tokens added for padding. Chroma receives a single write per snapshot. A save reuses the passages validated before the version was published. Pending or failed builds can be checked through the version's index endpoint.

Timing was measured from embedding through the Chroma write, with the model warm and a fresh ephemeral collection for each measurement. The grouping and single-write experiment was roughly even at 101 passages (0.410 s synchronous, 0.416 s async) and modestly faster at 404 passages (1.603 s synchronous, 1.542 s async, median of three). These are local timings. The async paths also let the server handle lightweight requests while a batch runs.

## Retrieval by format

Run from the checkout with `python -m tests.format_retrieval_eval`. Pass `--format .txt` to isolate a format or `--output /tmp/format-results.md` to choose an output. The script rebuilds each test index and appends Precision@5, Recall@5, MRR, nDCG@5, and the ceiling for Precision@5 to the [report](format-retrieval-results.md). The search methods within a row group use the same chunks and questions.

- Markdown (10 questions). Hybrid with 256-token windows and 32-token overlap led at 0.96 Precision@5 and 0.7798 Recall@5.
- Plain text (2 questions). All three retrievers reached the precision ceiling and found every relevant passage. Recursive windows scored 0.40 Precision@5 because the gold evidence matched more chunks, compared with 0.30 for fixed word windows and 0.20 for fixed token windows. That result gives little evidence for choosing a text-specific retriever.
- PDF (10 questions). Recursive 100-word chunks with hybrid search scored 0.90 Precision@5 and 0.5974 Recall@5. Fixed 100-word chunks with hybrid search scored 0.84 and 0.5462. Recursive dense search did better on MRR (1.00 vs. 0.95). The PDFs are generated from the labeled corpus with a simple text layout, so this measures page extraction and pagination on a controlled fixture.

## Verify the workspace

Run `python -m unittest discover -s tests -v` and `npm --prefix web run build`. In the workspace, import a text-native PDF with a distinctive phrase on the second page, ask about the phrase, and open the retrieved citation. Check that the preview highlights the phrase on page two. Replace the PDF and verify that the old citation still opens the original version.

See the [backend retrieval policy](14-configurable-pipeline.md) for model configuration and how it handles mixed folders.
