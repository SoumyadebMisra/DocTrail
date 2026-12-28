## Retrieval by file format (k=5)

Each index contains one format. Score questions with labeled evidence in that format.
The precision ceiling is the average of min(5, labeled chunks) / 5 for the same questions.

| Format | Chunking | Search | Questions | Precision@5 | Ceiling | Recall@5 | MRR | nDCG@5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| .md | Fixed 100/20 words | MiniLM | 10 | 0.8600 | 1.0000 | 0.5627 | 1.0000 | 0.8848 |
| .md | Fixed 100/20 words | BM25 | 10 | 0.8400 | 1.0000 | 0.5498 | 0.9000 | 0.8481 |
| .md | Fixed 100/20 words | Hybrid | 10 | 0.9200 | 1.0000 | 0.6079 | 1.0000 | 0.9384 |
| .md | Recursive 100/20 words | MiniLM | 10 | 0.8200 | 0.9800 | 0.5683 | 1.0000 | 0.8814 |
| .md | Recursive 100/20 words | BM25 | 10 | 0.7800 | 0.9800 | 0.5349 | 0.8833 | 0.8077 |
| .md | Recursive 100/20 words | Hybrid | 10 | 0.9000 | 0.9800 | 0.6200 | 0.9500 | 0.9214 |
| .md | Fixed 256/32 tokens | MiniLM | 10 | 0.8600 | 1.0000 | 0.7014 | 0.9500 | 0.8814 |
| .md | Fixed 256/32 tokens | BM25 | 10 | 0.8000 | 1.0000 | 0.6514 | 0.8667 | 0.8062 |
| .md | Fixed 256/32 tokens | Hybrid | 10 | 0.9600 | 1.0000 | 0.7798 | 1.0000 | 0.9723 |
| .md | Markdown sections | MiniLM | 10 | 0.8400 | 0.9800 | 0.7167 | 1.0000 | 0.9037 |
| .md | Markdown sections | BM25 | 10 | 0.8400 | 0.9800 | 0.7143 | 0.9250 | 0.8616 |
| .md | Markdown sections | Hybrid | 10 | 0.8600 | 0.9800 | 0.7286 | 1.0000 | 0.9062 |
| .txt | Fixed 100/20 words | MiniLM | 2 | 0.3000 | 0.3000 | 1.0000 | 1.0000 | 1.0000 |
| .txt | Fixed 100/20 words | BM25 | 2 | 0.3000 | 0.3000 | 1.0000 | 1.0000 | 1.0000 |
| .txt | Fixed 100/20 words | Hybrid | 2 | 0.3000 | 0.3000 | 1.0000 | 1.0000 | 1.0000 |
| .txt | Recursive 100/20 words | MiniLM | 2 | 0.4000 | 0.4000 | 1.0000 | 1.0000 | 1.0000 |
| .txt | Recursive 100/20 words | BM25 | 2 | 0.4000 | 0.4000 | 1.0000 | 1.0000 | 1.0000 |
| .txt | Recursive 100/20 words | Hybrid | 2 | 0.4000 | 0.4000 | 1.0000 | 1.0000 | 1.0000 |
| .txt | Fixed 256/32 tokens | MiniLM | 2 | 0.2000 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |
| .txt | Fixed 256/32 tokens | BM25 | 2 | 0.2000 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |
| .txt | Fixed 256/32 tokens | Hybrid | 2 | 0.2000 | 0.2000 | 1.0000 | 1.0000 | 1.0000 |


## Retrieval by file format (k=5)

Each index contains one format. Score questions with labeled evidence in that format.
The precision ceiling is the average of min(5, labeled chunks) / 5 for the same questions.

PDFs are text-native exports of the same labeled corpus. They test extraction and pagination on a controlled layout.

| Format | Chunking | Search | Questions | Precision@5 | Ceiling | Recall@5 | MRR | nDCG@5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| .pdf | Fixed 100/20 words | MiniLM | 10 | 0.8000 | 1.0000 | 0.5177 | 0.9000 | 0.7970 |
| .pdf | Fixed 100/20 words | BM25 | 10 | 0.8000 | 1.0000 | 0.5211 | 0.8500 | 0.7913 |
| .pdf | Fixed 100/20 words | Hybrid | 10 | 0.8400 | 1.0000 | 0.5462 | 0.9500 | 0.8577 |
| .pdf | Recursive 100/20 words | MiniLM | 10 | 0.8400 | 1.0000 | 0.5516 | 1.0000 | 0.8814 |
| .pdf | Recursive 100/20 words | BM25 | 10 | 0.7800 | 1.0000 | 0.5099 | 0.9000 | 0.7952 |
| .pdf | Recursive 100/20 words | Hybrid | 10 | 0.9000 | 1.0000 | 0.5974 | 0.9500 | 0.9091 |
