# Backend retrieval policy

The server picks how to index a file by format. Uploading a mixed folder applies these rules within the same saved snapshot.

| File format | Chunking | Overlap | Retrieval |
| --- | --- | --- | --- |
| Markdown and plain text | 256-token windows using the MiniLM tokenizer from the evaluation | 32 tokens | Hybrid |
| Text-native PDF | Recursive chunks of up to 100 words, kept within one page | Up to 20 words | Hybrid |

Hybrid retrieval combines MiniLM vector search with SQLite FTS5 BM25, then fuses their ranks. Mixed snapshots rank all formats together. DocTrail keeps the full passage for BM25, citations, and context. The embedding model applies its own sequence limit, including any special tokens it adds. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Retrieval experiments](format-retrieval-results.md)

## Server configuration

- `ASK_DOCS_EMBEDDING_MODEL` selects `minilm` (default) or `multi-qa-minilm`. The tokenizer used to set Markdown and text boundaries stays the same for reproducibility.
- `ASK_DOCS_BACKEND` chooses `search`, `local`, `cloud`, `gemini`, or `openai`. Use `ASK_DOCS_ANSWER_MODEL` to pick a model from that provider's configured list. Hosted model credentials stay in the server environment.
- `ASK_DOCS_ROUTER_MODEL` optionally uses an installed local Ollama model to plan natural-language table queries. The answer provider is configured separately. [Model routing](15-structured-data.md#optional-model-routing)
- Backend code can inject a different `IndexProfile`, passage loader, embedder, context builder, prompt renderer, or LLM adapter. Queries, saves, and index retries all use the server's configured pipeline. Its context builder still reserves up to 2,000 output tokens.

The Chroma cache key includes the saved snapshot, chunking policy, and embedding model. A new profile rebuilds derived data from the existing snapshot. Existing chats and citation targets load as before.

## Verify it

Run `python -m unittest tests.test_pipeline -v` to check hybrid retrieval, the two chunking rules in a mixed folder, and existing chat compatibility. In the browser, upload a folder with Markdown, text, and a PDF with selectable text. Ask about distinctive phrases from the files and open each citation. PDF citations should open the indicated page. The browser does not offer a model or pipeline settings menu.
