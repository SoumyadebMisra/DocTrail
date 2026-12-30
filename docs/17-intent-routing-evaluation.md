# Query routing comparison

**Decision. Keep rules as the default execution router for DocTrail.** Llama 3 handled more natural-language table requests and sometimes ran valid SQLite queries that answered a different question. Keep model routing opt-in. For broader use, let the model propose a table, operation, and filters for the user to confirm before execution.

## Results

The table below records the original comparison. The default router now also resolves plain-language queries against the selected spreadsheet schema. In a rerun on the same development fixture, these expanded rules handled 36/36 natural-language cases and all four explicit command controls, with zero incorrect SQLite results and a median routing time of about 0.1 ms. This fixture was used to develop the rules. A separate set of real questions is needed to measure generalization.

The success counts require both the right intent and a correct plan where applicable.

| Request category | Cases | Rules | Llama 3 with rule fallback |
| --- | ---: | ---: | ---: |
| Document lookup | 8 | 8 | 8 |
| Exact table query | 12 | 3 | 8 |
| Table query plus document lookup | 8 | 1 | 4 |
| Ambiguous or unsupported request | 8 | 3 | 0 |
| **Natural-language total** | **36** | **15 (42%)** | **20 (56%)** |
| Explicit command controls | 4 | 4 | 4 |

| Natural-language metric | Rules | Llama 3 with rule fallback |
| --- | ---: | ---: |
| Correct intent label | 15/36 | 26/36 |
| Executed a wrong exact result | 0/36 | 11/36 |
| Median routing latency | 0.02 ms | 2.84 s |
| 95th-percentile routing latency | 0.04 ms | 3.74 s |

The model fixed 10 cases that rules missed and regressed five cases that rules handled correctly. The 11 incorrect SQLite results include six cases with the correct route label and five cases that needed clarification. The model fell back to rules on five natural-language requests. Both paths passed all four explicit commands without a model call. The eight document lookups had identical success rates, with the model adding a median of 1.22 seconds for that group.

### Examples that drove the decision

| Request | Rule outcome | Model outcome |
| --- | --- | --- |
| Add up amounts for paid claims | Sent to ordinary retrieval | Correctly produced a SQLite sum of 81 |
| Explain the damaged parcel policy and sum paid claim amounts | Sent the full question to ordinary retrieval | Correctly routed the policy phrase and the SQLite sum |
| Count shipments received in April | Correctly counted 3 across all years | Inserted 2022 and returned 0 |
| Count delivered shipments in March 2026 | Missed the exact route | Dropped the Delivered filter and returned 3 for 2 qualifying shipments |
| Count a missing refunds workbook | Asked for an explicit table | Selected Shipments and returned 3 |

Rules have a separate reliability gap. A natural-language calculation can fall through to search, where the evidence covers the retrieved passages. The zero wrong SQLite results for rules cover the SQL branch. Numeric claims produced by RAG require a separate evaluation.

### Implications for DocTrail

- Keep explicit `/table` and the spreadsheet query shortcut as the dependable path to exact results. Improve clarification for recognizable calculations the rules cannot resolve, especially when there is no unique table or the operation is unsupported.
- If DocTrail uses a model to translate natural-language requests, show the chosen version, file and sheet, operation, and filters before running the calculation. User confirmation can catch a missing filter or an inferred year even when the plan passes schema validation.
- Keep local model routing disabled on the current staging configuration. The repo documents a 512 MB service budget and the tested Ollama model has a 4.7 GB weight file. The model path also added seconds of latency on the laptop used for this run. [Staging configuration](11-deployment.md#render-staging)

These results apply to the synthetic fixture, deliberately challenging set of queries, and tested model. Expand the labeled set with real, anonymized questions before fine-tuning. Score correct table and filter selection and appropriate clarification separately from intent.

## What was tested

The original comparison used the earlier rule-based router with and without `ASK_DOCS_ROUTER_MODEL=llama3`. In both modes, explicit `/table` commands use the same parser. The benchmark's model path gives Ollama the question and the selected snapshot's table metadata, validates the plan, and falls back to the earlier rules if the model fails or returns malformed output. The `--natural-rules` mode measures the expanded rules separately.

The labeled fixture contains one XLSX workbook with two sheets and one CSV. It includes similar columns across tables, dates across years, and identifiers with leading zeros. There are 36 natural-language questions and four explicit command controls. The natural-language questions test prose lookups, exact table operations, requests requiring both document search and SQL, and requests that should produce a clarification.

A correct result requires the expected intent. For an exact route, the resolved operation, file, sheet, column, filters, and citation coordinates must also match the reference command. Mixed routes must retain the document phrase. An incorrect plan that SQLite accepts counts as a wrong exact result, even when the result looks plausible. The benchmark scores routing and plan execution.

Timings cover routing, including the local model call and workbook catalog preparation when used. SQLite execution, answer generation, and snapshot downloads are outside the timings. For each case, the rules timing is the median of 51 calls and the model timing is one observed call after a warm-up. The run used an Apple M3 with 16 GB of memory, Ollama 0.30.8, and the local `llama3` model (ID `365c0bd3c000`).

## Reproduce

Run from the project root with the project environment active and local Ollama already serving the model.

```sh
python -m tests.intent_router_eval --model llama3 --natural-rules --output /tmp/doctrail-intent-results.json
```

Leave out `--model` to compare the original and expanded rules without Ollama. The JSON includes the question, expected label, routes, SQLite outcomes, fallback flags, and timings for each case.
