# LangGraph query orchestration

LangGraph handles every DocTrail query. Start FastAPI as usual. The runtime builds one graph when the app starts, and each request supplies its existing authorized snapshot loader. The graph returns the assembled answer, evidence, and citations to the workspace API. Its state stays in process. The optional LangSmith integration publishes separate timing spans. [LangGraph runtime context](https://docs.langchain.com/oss/python/langgraph/graph-api#runtime-context)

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
LANGSMITH_TRACING=false ASK_DOCS_ROUTER_MODEL='' HF_HUB_OFFLINE=1 \
  ASK_DOCS_EMBEDDING_MODEL=minilm OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m tests.orchestration_eval --runs 400 --output /tmp/doctrail-langgraph.json
```

The benchmark reads the same saved snapshot on every request. It exercises real MiniLM, BM25, RRF, and SQLite with a fixed answer fixture. It measures warm retrieval and orchestration separately from storage downloads, cold indexing, model-provider latency, and trace export. P95 is the latency at or below which 95% of the measured runs completed. The runner sorts the samples and uses the nearest rank, rounding up to the next sample when needed. The tests check mixed branch overlap, shared snapshot loading, one generation call, and timing-only trace payloads.

## Read a timing trace

The root span measures the API handler, including project and chat access and saving the turn. The `langgraph` child shows snapshot loading, classification and the retrieval branches. A cold document query adds `build_snapshot_index` with parsing, model loading, vector embedding and BM25 construction. A warm query reuses the index and shows MiniLM plus Chroma and BM25 timings. SQLite has a separate span. Mixed requests can run both branches at once, so the total wall-clock time can be shorter than the sum of the branches. Answer timing distinguishes prompt packing from the model call. [Render setup](11-deployment.md#enable-langsmith-timing-on-render)

## Local results

P95 milliseconds over 400 warm runs per case. All runs used the same Mac, fixture, and one CPU thread for MiniLM. Full answers, evidence, and citations matched. The classifier preview is a separate local experiment. The deployment branch column measures the pushed app code locally with tracing disabled.

| Question | Pre-optimization | Optimized release (`8b6334d`) | Local classifier preview | Deployment branch |
| --- | ---: | ---: | ---: | ---: |
| Policy lookup | 6.02 | 5.34 | 5.48 | 5.22 |
| Exact count | 5.21 | 1.68 | 1.83 | 1.64 |
| Mixed | 10.09 | 5.94 | 6.20 | 5.81 |

Before caching, profiling showed that parsing the sample workbook took about 2.54 ms per request. A cache miss still pays the parse cost. The timings cover the local warm query path.
