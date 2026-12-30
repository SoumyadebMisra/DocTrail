# LangGraph query orchestration

LangGraph handles every DocTrail query. Start FastAPI as usual. The runtime builds one graph when the app starts, and each request supplies its existing authorized snapshot loader. The graph returns the assembled answer, evidence, and citations to the workspace API. Its state stays in process and external tracing is disabled. [LangGraph runtime context](https://docs.langchain.com/oss/python/langgraph/graph-api#runtime-context)

```mermaid
flowchart TD
    API["FastAPI authorizes selected saved versions"] --> Prepare["Classify once and load each selected snapshot"]
    Prepare -->|"Lookup only"| AnswerDocs["Hybrid retrieval and answer"]
    Prepare -->|"Calculation only"| AnswerTable["SQLite and exact answer"]
    Prepare -->|"Mixed question"| Search["Hybrid retrieval with RRF"]
    Prepare -->|"Mixed question"| Table["Exact SQLite retrieval"]
    Search --> Answer["Join both branches and assemble once"]
    Table --> Answer
```

## Optimizations

- The preparation node classifies and loads the snapshot in one graph step. Single-branch routes retrieve and answer in one node. Mixed questions continue to run both retrieval nodes concurrently and join their outputs before generation. An output schema returns only the assembled result. [LangGraph edges and state](https://docs.langchain.com/oss/python/langgraph/graph-api)
- The hybrid branch reuses ready indexes without starting a build task. A worker call handles the existing embedder lookup and hybrid retrieval together, with the same ranking and citation logic.
- A process-local cache holds up to four parsed XLSX workbooks of up to 256 KiB each. It keys on the original bytes and path so replacing a workbook selects its own parsed rows. Access is still checked for each snapshot load, and SQLite computes each requested filter or aggregate from the matching workbook.

## Verify it

Run the tests and the benchmark from the repository root.

```bash
python -m unittest discover -s tests -v
HF_HUB_OFFLINE=1 ASK_DOCS_EMBEDDING_MODEL=minilm OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m tests.orchestration_eval --runs 80 --output /tmp/doctrail-langgraph.json
```

The benchmark reads the same saved snapshot on every request. It exercises real MiniLM, BM25, RRF, and SQLite with a fixed answer fixture to measure retrieval and orchestration without model-provider latency. The test suite verifies the mixed branches overlap, one snapshot load serves both branches, and the answer model is called once.

### Local result

Median milliseconds over 80 warm runs per case. The earlier and current graph ran on the same macOS checkout and fixture, with one CPU thread configured for MiniLM. The full answer, evidence, and citations matched for every case.

| Question | Earlier LangGraph | Shorter graph | Current LangGraph | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Policy lookup | 5.84 | 5.45 | 5.13 | 12% |
| Exact count | 4.73 | 4.41 | 1.44 | 70% |
| Mixed | 9.31 | 9.25 | 5.79 | 38% |

Before caching, profiling showed that parsing the sample workbook took about 2.54 ms per request. A cache miss still pays the parse cost. The timings cover the local warm query path.
