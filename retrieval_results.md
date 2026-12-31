# Retrieval metrics

Macro-average over answerable questions. Out-of-scope questions are searched and excluded from these ranking metrics. MRR uses the full ranking.

The expanded- runs use the larger handbook and updated evidence labels. Earlier rows use the original corpus. Compare strategies within the same corpus. Expanded recall counts every labeled relevant chunk, including alternate sources for the same fact. Each answerable question has at least five relevant chunks across the tested strategies, so their Precision@5 ceiling is 1.0.

The compare- runs use the expanded corpus and the same 15 questions. Each retrieval method scores the same five result slots for a given chunking strategy. Hybrid combines the full MiniLM and SQLite FTS5 BM25 rankings with equal-weight reciprocal rank fusion. For markers-removed runs, a disposable copy keeps the heading words and removes their Markdown markers before indexing.

Recursive rows use paragraph, sentence, and word boundaries with a 100-word maximum and up to 20 words of overlap. Parent expansion kept the same ranking and expanded one eligible group to at most 200 words. With recursive hybrid, this moved mean context from 376.3 to 439.2 words and left the mean labeled evidence count at 7.6 snippets.

| Test ID | k | Precision@k | Recall@k | MRR | nDCG@k |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 3 | 0.5667 | 0.9500 | 0.9500 | 0.9307 |
| experiment-2 | 3 | 0.5667 | 0.9500 | 0.9500 | 0.9307 |
| k-sweep | 3 | 0.5667 | 0.9500 | 0.9500 | 0.9307 |
| k-sweep | 5 | 0.3600 | 1.0000 | 0.9500 | 0.9571 |
| k-sweep | 7 | 0.2571 | 1.0000 | 0.9500 | 0.9571 |
| k-sweep | 9 | 0.2000 | 1.0000 | 0.9500 | 0.9571 |
| fixed-windows | 5 | 0.3600 | 1.0000 | 0.9500 | 0.9571 |
| heading-prefix | 5 | 0.3600 | 1.0000 | 0.9500 | 0.9490 |
| markdown-sections | 5 | 0.3400 | 1.0000 | 1.0000 | 0.9717 |
| parent-expansion | 5 | 0.3400 | 1.0000 | 1.0000 | 0.9717 |
| tokens-A-256-32 | 5 | 0.2200 | 1.0000 | 0.9500 | 0.9551 |
| tokens-B-512-64 | 5 | 0.2200 | 1.0000 | 1.0000 | 0.9920 |
| tokens-C-1024-128 | 5 | 0.2200 | 1.0000 | 1.0000 | 0.9920 |
| expanded-fixed-windows | 5 | 0.8400 | 0.5246 | 0.9500 | 0.8509 |
| expanded-heading-prefix | 5 | 0.8200 | 0.5135 | 0.9500 | 0.8339 |
| expanded-markdown-sections | 5 | 0.8400 | 0.6738 | 1.0000 | 0.8867 |
| expanded-parent-expansion | 5 | 0.8400 | 0.6738 | 1.0000 | 0.8867 |
| expanded-tokens-A-256-32 | 5 | 0.8400 | 0.6604 | 0.9500 | 0.8683 |
| expanded-tokens-B-512-64 | 5 | 0.7400 | 0.6105 | 1.0000 | 0.8135 |
| expanded-tokens-C-1024-128 | 5 | 0.5600 | 0.4876 | 1.0000 | 0.6667 |
| compare-markdown-sections-minilm | 5 | 0.8400 | 0.6738 | 1.0000 | 0.8867 |
| compare-markdown-sections-bm25 | 5 | 0.8400 | 0.6690 | 0.8083 | 0.8108 |
| compare-markdown-sections-hybrid | 5 | 0.8400 | 0.6714 | 0.9500 | 0.8547 |
| compare-fixed-100-20-minilm | 5 | 0.8400 | 0.5246 | 0.9500 | 0.8509 |
| compare-fixed-100-20-bm25 | 5 | 0.8400 | 0.5270 | 0.8500 | 0.8258 |
| compare-fixed-100-20-hybrid | 5 | 0.9200 | 0.5810 | 0.9500 | 0.9176 |
| compare-fixed-100-20-with-headings-minilm | 5 | 0.8200 | 0.5135 | 0.9500 | 0.8339 |
| compare-fixed-100-20-with-headings-bm25 | 5 | 0.8400 | 0.5270 | 0.9000 | 0.8369 |
| compare-fixed-100-20-with-headings-hybrid | 5 | 0.9000 | 0.5667 | 0.9500 | 0.8956 |
| compare-token-256-32-minilm | 5 | 0.8400 | 0.6604 | 0.9500 | 0.8683 |
| compare-token-256-32-bm25 | 5 | 0.8200 | 0.6470 | 0.8750 | 0.8199 |
| compare-token-256-32-hybrid | 5 | 0.9400 | 0.7387 | 1.0000 | 0.9553 |
| compare-markers-removed-fixed-minilm | 5 | 0.8400 | 0.5491 | 0.9500 | 0.8470 |
| compare-markers-removed-sections-minilm | 5 | 0.8800 | 0.7024 | 1.0000 | 0.9009 |
| compare-recursive-100-20-minilm | 5 | 0.8200 | 0.5224 | 1.0000 | 0.8683 |
| compare-recursive-100-20-bm25 | 5 | 0.7800 | 0.4933 | 0.9000 | 0.7907 |
| compare-recursive-100-20-hybrid | 5 | 0.9200 | 0.5950 | 0.9500 | 0.9237 |
| compare-recursive-markers-removed-minilm | 5 | 0.8400 | 0.5363 | 0.9500 | 0.8704 |
