# Render memory and retrieval evaluation

Render reported that instance `w8gbx` crossed its memory limit. The event identifies the failure mode. There is no request trace identifying the document, project, or stage from that incident. A local Linux ARM64 Docker reproduction with the earlier deployment code at `c21704a` and a 512 MiB cap recorded two OOM kills with exit 137. One occurred while tokenizing a dense 2 MiB plain-text file. The other occurred while building the first roughly 180-passage snapshot. With a higher diagnostic memory cap, usage rose sharply during full-precision ONNX model loading and embedding.

## Changes

- Markdown and plain text tokenization reads bounded blocks at whitespace boundaries. A rolling window preserves overlap, original text and citation lines across blocks. The existing 2,000-passage limit can now stop the work before the rest of a file is tokenized. The app asks for whitespace or line breaks when it cannot find a safe boundary within 32,768 characters.
- The deployment runs the published 8-bit MiniLM models through ONNX Runtime with smaller inference batches. Both ONNX variants still use the original pooling and normalization. [Default model exports](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/main/onnx). [Multi-QA model exports](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1/tree/main/onnx).
- Chroma keeps its rebuildable index on temporary disk in the container. The app evicts the least recently used index before building a fifth and writes each batch into the new collection. Searches cannot see partially built indexes. Supabase snapshots remain authoritative.
- A short question with signs of a follow-up can use the previous question. Self-contained questions use their own text. Version scope is resolved and checked before retrieval. Spreadsheet routing asks for clarification when an explicit sheet is missing and checks punctuation in quoted filter values.

## Memory under a 512 MiB cap

These runs used the same ARM64 runtime dependencies, synthetic text, and a single CPU. The repeated-build run varied the snapshot ID and included a search after each build. Peak values include memory attributed to the container by the Linux kernel, including its file cache.

| Deployment configuration | Dense 2 MiB text | Repeated builds of about 180 passages | Peak |
|---|---|---|---:|
| Before changes | OOM during tokenization | OOM on the first build in a separate run | Hit limit |
| Bounded tokenizer, 8-bit model, temporary disk cache | Passage limit returned | 18 builds completed | 400.4 MiB |

The final ARM64 Docker image also passed the guest upload, version confirmation and follow-up smoke test at 0.1 CPU and 512 MiB. The first query took 1.9 seconds, the follow-up took 0.1 seconds, and the cgroup peak was 219.9 MiB. These timings are for the two-file smoke fixture. The six-version indexing stress run at 0.1 CPU finished at a 312.0 MiB peak. In a separate run at 1 CPU, the final image indexed and queried a 1,998-passage text snapshot in 63.0 seconds with a 344.4 MiB peak. On the Free tier, this amount of work can take substantially longer.

## Retrieval diagnostics

Top-three ranking with the same company-doc labels, questions, and RRF settings. The evaluation has 10 answerable questions and five irrelevant questions. The PDF corpus is a text-native replica. Precision on PDFs dropped by one relevant result across 30 answerable ranking positions. RRF top-30 retained all labeled snippets on both corpora after the change.

| Corpus | Precision@3 before → after | Recall@3 before → after | MRR@3 before → after | nDCG@3 before → after |
|---|---:|---:|---:|---:|
| Markdown and text | .967 → .967 | .458 → .458 | 1.000 → 1.000 | .977 → .970 |
| PDF replica | .967 → .933 | .390 → .377 | .950 → .950 | .953 → .930 |

A separate diagnostic compared three-turn history with the new query resolver, using the 8-bit model for both. Each row is 20 trials drawn from ten synthetic questions and two history variants.

| Scenario | Old Precision@3 | New Precision@3 |
|---|---:|---:|
| Markdown/text topic switch | 46.7% | 83.3% |
| Markdown/text follow-up | 26.7% | 96.7% |
| PDF replica topic switch | 31.7% | 88.3% |
| PDF replica follow-up | 23.3% | 93.3% |

The two spreadsheet regression cases now ask for clarification instead of counting rows in the wrong sheet or returning a different quoted SKU. The existing router harness still passed its 36 natural-language cases and four command controls. These diagnostics measure retrieval and plan correctness. Answer generation quality needs a separate evaluation.

## Reproduce

Run at the repository root.

```sh
docker build -t doctrail:stress .
docker run --rm --no-healthcheck --memory 512m --memory-swap 512m --cpus 0.1 --network none \
  --volume "$PWD/scripts/stress_workspace_memory.py:/workspace/stress_workspace_memory.py:ro" \
  doctrail:stress python /workspace/stress_workspace_memory.py
```

Use `--snapshots 18 --passages 180` with `--cpus 1` to repeat the longer Docker probe. Run `python -m tests.hybrid_reranking_eval --output /tmp/doctrail-retrieval.json` with `ASK_DOCS_EMBEDDING_BACKEND=onnx` and then `onnx-int8` to compare the model variants in a development environment with the corresponding weights. Add `--pdf-replica` for the PDF run.
