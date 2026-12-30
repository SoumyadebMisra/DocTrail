# Hybrid candidate recall and cross-encoder reranking

We evaluated whether DocTrail should keep more chunks after hybrid retrieval and rescore them before building the answer prompt. The deployed retrieval settings stayed in place during the experiment.

## Setup

Both runs used the same 15 company questions. Ranking metrics average the 10 answerable questions. The other five are used to check abstention during generation. The Markdown and text corpus has 19 files and 46 chunks using the production 256-token windows with 32-token overlap. The text-native PDF replica has 132 chunks using the production recursive PDF profile. Its pages were generated from the same documents. The PDF run tests the splitting and extraction path using familiar content.

We used the same MiniLM embeddings, Chroma, SQLite BM25, RRF with a rank constant of 60, and gold snippets for all comparisons. Each search channel returned up to 30 chunks before deduplication. The cross-encoder was `cross-encoder/ms-marco-MiniLM-L6-v2` at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. It rescored the fused top 30. `Recall@k` measures the share of labeled relevant chunks found within the first k. Alternative passages that restate the same answer can each count as relevant. MRR@k measures the position of the first labeled hit within the same cutoff.

## Candidate recall before reranking

| Corpus | Mean unique candidates from 30+30 | Union chunk recall | RRF top-30 chunk recall | RRF top-30 labeled snippet coverage |
| --- | ---: | ---: | ---: | ---: |
| Markdown and text | 37.1 | 100% | 100% | 100% |
| PDF replicas | 43.2 | 100% | 100% | 100% |

The Markdown and text collection has 46 chunks total. To test exactly 60 unique candidates, we drew up to 60 from each channel on the 132-chunk PDF replica and alternated hits until the combined pool reached 60. Its union still had 100% recall. After fusion, chunk recall at 30 was 99%, and snippet coverage remained 100%. On the damaged-zipper question, RRF dropped one copy of the personalization exception but retained an overlapping chunk with the same sentence. The 60-unique control produced the same aggregate final ranking metrics at five and eight. Looking at more candidates did not recover any new labeled evidence on this corpus.

## Final rankings

| Corpus | Ranking | Precision@k | Recall@k | MRR@k | nDCG@k |
| --- | --- | ---: | ---: | ---: | ---: |
| Markdown and text | Production RRF @3 | 0.9667 | 0.4582 | 1.0000 | 0.9765 |
| Markdown and text | RRF @5 | 0.9400 | 0.7387 | 1.0000 | 0.9553 |
| Markdown and text | Cross-encoder @5 | 0.9000 | 0.7137 | 1.0000 | 0.9267 |
| Markdown and text | RRF @8 | 0.7125 | 0.8881 | 1.0000 | 0.9175 |
| Markdown and text | Cross-encoder @8 | 0.6750 | 0.8482 | 1.0000 | 0.8857 |
| PDF replicas | Production RRF @3 | 0.9667 | 0.3895 | 0.9500 | 0.9531 |
| PDF replicas | RRF @5 | 0.9000 | 0.5974 | 0.9500 | 0.9091 |
| PDF replicas | Cross-encoder @5 | 0.9200 | 0.6099 | 1.0000 | 0.9437 |
| PDF replicas | RRF @8 | 0.8250 | 0.8602 | 0.9500 | 0.9080 |
| PDF replicas | Cross-encoder @8 | 0.8125 | 0.8477 | 1.0000 | 0.9174 |

On the refund timing question, the cross-encoder moved an arrival-damage procedure into the Markdown/text top five and pushed out a finance passage that states the refund deadline. On the PDF gift-return question, it moved a passage confirming both gift-receipt eligibility and emailed store credit into the top five. The first labeled hit moved from second to first. On one Mac CPU thread, reranking alone added about 576 ms p95 on Markdown/text and 301 ms p95 on the PDF replicas. Hybrid candidate retrieval was about 6 ms p95 in both runs. With 15 questions, p95 is the slowest observed sample under the nearest-rank definition.

## Context budget and next experiment

The default local model budget admitted an average of one Markdown/text chunk per answerable question at every cutoff. At the 8,192-unit prompt cap, the eight-chunk variants admitted only 5.5 chunks on average. DocTrail's current input estimator counts UTF-8 bytes conservatively. Compare the evidence that survives prompt packing before comparing answers or raising the output cutoff.

Keep RRF as the default. RRF at five is the simpler candidate for a larger context. Validate it with held-out questions and closer distractors, including real PDFs, before rollout. Score the distinct facts needed to answer each question in addition to labeled chunk recall. If recall is low in the candidate union but the evidence exists in the index, test query rewriting or adjust the two channel depths. If the evidence is split across windows or missing from the index, fix extraction or test adjoining chunks. A cross-encoder can only rescore the chunks it receives.

## Reproduce

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -m tests.hybrid_reranking_eval --output /tmp/rerank-audit.json
python -m tests.hybrid_reranking_eval --reranker cross-encoder/ms-marco-MiniLM-L6-v2 \
  --output /tmp/rerank-text.json
python -m tests.hybrid_reranking_eval --pdf-replica --candidates 60 --unique-pool 60 \
  --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --output /tmp/rerank-pdf-60.json
```

The JSON records candidate recall, gold snippets, chunk text, per-question rankings, reranker scores, and which chunks survive prompt packing. Pass a cached model directory and set `HF_HUB_OFFLINE=1` to use local model files.

With an installed `llama3` model and Ollama listening on port 11434, run the generated-answer comparison on the Markdown and text corpus.

```sh
ASK_DOCS_CONTEXT_WINDOW=8192 python -m tests.hybrid_reranking_eval \
  --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --llm llama3 \
  --generation-cutoff 5 --output /tmp/rerank-answers.json
```

The three variants use the same model, 8,192-token model window, reserved output headroom, prompt template, and 180-token generation cap. The production ranking supplied three passages on average. The two top-five variants each supplied 3.8 after packing. The run rotates variant order and records the displayed answer, raw answer, citations, and elapsed generation time.

### Local Llama 3 answer results

We graded displayed answers against the core facts in the previous [reranking evaluation](../reranking_results.md). A correct answer includes those facts with usable citations and avoids material errors. These results cover one run on the Markdown and text corpus at cutoffs of three and five.

| Context | Fully correct answers | Correct abstentions | Answerable questions that missed the rubric |
| --- | ---: | ---: | --- |
| Production RRF @3 | 6/10 | 5/5 | Q5 warranty, Q7 arrival damage, Q9 refund timing, Q10 bulk order |
| RRF @5 | 7/10 | 5/5 | Q5 warranty, Q9 refund timing, Q10 bulk order |
| Cross-encoder @5 | 8/10 | 5/5 | Q5 warranty, Q10 bulk order |

RRF and the cross-encoder at five answered the arrival-damage question. The top-three answer cited a source outside the packed context, so DocTrail displayed its fallback. For refund timing, only the cross-encoder run gave both windows without adding a calendar date. On the bulk-order question, all three runs retrieved the supporting business policy and still displayed the fallback. These cases separate losses during retrieval, losses during prompt packing, and mistakes during generation.
