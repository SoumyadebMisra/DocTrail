"""Audit candidate recall before reranking a single unstructured snapshot."""

import argparse
import asyncio
from contextlib import closing
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from textwrap import wrap
from time import perf_counter

from askmydocs.answering import cited_answer
from askmydocs.generation import generate_answer
from askmydocs.ingestion import TEXT_EXTENSIONS
from askmydocs.lexical import build_lexical, lexical_rank, reciprocal_rank_fusion
from askmydocs.service.rag import HYBRID_CANDIDATES, Indexes, default_model, index_batches
from askmydocs.token_budget import MAX_PROMPT_TOKENS, pack_prompt, token_budget
from askmydocs.vector_store import open_collection, search
from tests.retrieval_chunking_eval import covered_evidence
from tests.test_retrieval_corpus import DOCUMENTS, normalize, read_labeled_questions, retrieval_metrics


def documents_and_labels(pdf_replica):
    questions, labels = read_labeled_questions()
    documents = {}
    for path in sorted(DOCUMENTS.rglob("*")):
        if path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS:
            documents[path.relative_to(DOCUMENTS).as_posix()] = path.read_text(encoding="utf-8")
    if pdf_replica:
        from pymupdf import open as open_pdf
        from tests.format_retrieval_eval import pdf_test_text

        replicas = {}
        for path, text in documents.items():
            lines = [line for paragraph in pdf_test_text(text).splitlines()
                     for line in wrap(paragraph, width=86, break_long_words=False, break_on_hyphens=False) or [""]]
            with open_pdf() as pdf:
                for start in range(0, len(lines), 52):
                    pdf.new_page().insert_text((36, 36), "\n".join(lines[start:start + 52]), fontsize=10)
                replicas[path + ".pdf"] = pdf.tobytes()
        documents = replicas
    labels = {
        question: {source + (".pdf" if pdf_replica else ""): [
            normalize(pdf_test_text(snippet) if pdf_replica else snippet) for snippet in snippets
        ] for source, snippets in evidence.items()}
        for question, evidence in labels.items()
    }
    return questions, documents, labels


def recall(group, gold):
    return len(set(group) & gold) / len(gold) if gold else 0.0


def bound_union(rankings, size):
    """Take alternating dense and lexical hits until the union reaches the requested size."""
    bounded = [[], []]
    seen = set()
    for rank in range(max(map(len, rankings))):
        for ranking, prefix in zip(rankings, bounded, strict=True):
            if rank < len(ranking) and (len(seen) < size or ranking[rank] in seen):
                prefix.append(ranking[rank])
                seen.add(ranking[rank])
        if len(seen) == size:
            break
    return bounded


def candidates(question, collection, db, embedder, limit, unique_pool=None):
    start = perf_counter()
    dense = [item["id"] for item in search(question, collection, embedder, k=limit)]
    lexical = lexical_rank(db, question, limit=limit)
    if unique_pool:
        dense, lexical = bound_union((dense, lexical), unique_pool)
    fused = reciprocal_rank_fusion(dense, lexical)
    return dense, lexical, fused, (perf_counter() - start) * 1_000


def packed_ids(question, ranking, by_id, budget):
    hits = [{**by_id[identifier], "id": identifier, "path": by_id[identifier]["source"],
             "version_label": "v1"} for identifier in ranking]
    packed = pack_prompt(question, hits, [], None, budget)
    return packed, [item["id"] for item in packed.labels.values()]


def evaluate(args):
    questions, documents, labels = documents_and_labels(args.pdf_replica)
    chunks = Indexes().default_plan().load_chunks(documents)
    by_id = {f"{chunk['source']}#{chunk['chunk_index']}": chunk for chunk in chunks}
    embedder = default_model()
    rows = []
    print(f"{len(documents)} files, {len(chunks)} chunks, {len(questions)} questions", flush=True)
    with TemporaryDirectory() as directory, closing(build_lexical(
        (identifier, chunk["text"]) for identifier, chunk in by_id.items()
    )) as db:
        collection = open_collection(Path(directory) / "index", create=True)
        asyncio.run(index_batches(collection, embedder, chunks))
        for number, question in enumerate(questions, 1):
            dense, lexical, fused, latency = candidates(
                question, collection, db, embedder, args.candidates, args.unique_pool,
            )
            baseline = fused if args.candidates == HYBRID_CANDIDATES and not args.unique_pool else candidates(
                question, collection, db, embedder, HYBRID_CANDIDATES,
            )[2]
            evidence = labels[question]
            snippets = {(source, snippet) for source, items in evidence.items() for snippet in items}
            covered = {identifier: covered_evidence([chunk], evidence) for identifier, chunk in by_id.items()}
            relevant = {identifier for identifier, items in covered.items() if items}
            stages = {"dense": dense, "bm25": lexical, "union": list(dict.fromkeys([*dense, *lexical])),
                      "rrf30": fused[:30], "index": list(by_id)}
            rows.append({
                "number": number, "question": question, "answerable": bool(evidence),
                "gold_chunks": sorted(relevant), "gold_snippets": sorted(snippets),
                "chunk_snippets": {identifier: sorted(covered[identifier]) for identifier in sorted(relevant)},
                "candidate_stats": {
                    name: {"count": len(group), "chunk_recall": recall(group, relevant),
                           "snippet_recall": recall(set().union(*(covered[item] for item in group)), snippets)}
                    for name, group in stages.items()
                },
                "rankings": {"production": baseline[:3], "rrf": fused[:30]},
                "candidate_ms": latency,
            })

    answerable = [row for row in rows if row["answerable"]]
    print("\n| Candidate stage | Mean chunks | Chunk recall | Snippet recall |", flush=True)
    print("| --- | ---: | ---: | ---: |", flush=True)
    for stage in answerable[0]["candidate_stats"]:
        values = [row["candidate_stats"][stage] for row in answerable]
        print(f"| {stage} | {mean(x['count'] for x in values):.1f} | "
              f"{mean(x['chunk_recall'] for x in values):.4f} | {mean(x['snippet_recall'] for x in values):.4f} |",
              flush=True)
    if args.reranker:
        from sentence_transformers import CrossEncoder
        from tests.reranking_eval import rerank

        model = CrossEncoder(str(args.reranker), device="cpu")
        rerank(questions[0], [{**by_id[item], "id": item} for item in rows[0]["rankings"]["rrf"]], model)
        for row in rows:
            hits = [{**by_id[item], "id": item} for item in row["rankings"]["rrf"]]
            start = perf_counter()
            ranked = rerank(row["question"], hits, model)
            row["rerank_ms"] = (perf_counter() - start) * 1_000
            row["rankings"]["cross"] = [item["id"] for item in ranked]
            row["reranker_scores"] = {item["id"]: item["reranker_score"] for item in ranked}
        times = sorted(row["rerank_ms"] for row in rows)
        print(f"\nCross-encoder latency: median {median(times):.1f} ms, p95 {times[ceil(.95 * len(times)) - 1]:.1f} ms.")

    runs = [("production", 3), ("rrf", 5), ("rrf", 8)]
    if args.reranker:
        runs.extend((("cross", 5), ("cross", 8)))
    budget = token_budget("local", args.llm or "llama3")
    print("\n| Run | Precision | Recall | MRR@k | nDCG | Mean sent chunks (local / max prompt) |")
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    for method, cutoff in runs:
        label = f"{method}@{cutoff}"
        for row in rows:
            ranking = row["rankings"][method][:cutoff]
            _, local = packed_ids(row["question"], ranking, by_id, budget.input_budget)
            _, full = packed_ids(row["question"], ranking, by_id, MAX_PROMPT_TOKENS)
            row.setdefault("runs", {})[label] = {
                "metrics": retrieval_metrics(ranking, set(row["gold_chunks"]), k=cutoff) if row["answerable"] else None,
                "local_context": local,
                "max_context": full,
            }
        cases = [row["runs"][label] for row in answerable]
        scores = " | ".join(f"{mean(items):.4f}" for items in zip(*(case["metrics"] for case in cases)))
        print(f"| {label} | {scores} | {mean(len(x['local_context']) for x in cases):.1f} / "
              f"{mean(len(x['max_context']) for x in cases):.1f} |", flush=True)

    def save():
        args.output.write_text(json.dumps({"chunks": by_id, "questions": rows}, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")

    save()
    if args.llm:
        comparisons = [("production", 3), ("rrf", args.generation_cutoff), ("cross", args.generation_cutoff)]
        for index, row in enumerate(rows):
            # Rotate order and use one model and one budget for all runs.
            offset = index % len(comparisons)
            for method, cutoff in comparisons[offset:] + comparisons[:offset]:
                packed, _ = packed_ids(row["question"], row["rankings"][method][:cutoff], by_id, budget.input_budget)
                start = perf_counter()
                raw = generate_answer(packed.text, model=args.llm, cloud=False,
                                      max_output_tokens=180, context_window=budget.context_window)
                answer, citations = cited_answer(raw, packed.labels)
                row["runs"][f"{method}@{cutoff}"].update(
                    answer=answer, raw=raw, citations=[item["id"] for item in citations.values()],
                    generation_ms=(perf_counter() - start) * 1_000,
                )
            save()
            print(f"Generated answers for question {row['number']}/{len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=int, default=30, help="Maximum candidates per search channel")
    parser.add_argument("--unique-pool", type=int, help="Optional cap on unique candidates before RRF")
    parser.add_argument("--reranker", help="Cross-encoder checkpoint or cached local path")
    parser.add_argument("--pdf-replica", action="store_true", help="Use a text-native PDF copy of the same corpus")
    parser.add_argument("--llm", help="Optional local Ollama model for answer comparison")
    parser.add_argument("--generation-cutoff", type=int, choices=(5, 8), default=5)
    args = parser.parse_args()
    if args.candidates < 1 or (args.unique_pool is not None and args.unique_pool < 30):
        parser.error("Channel candidates must be positive and --unique-pool must be at least 30.")
    if args.llm and not args.reranker:
        parser.error("--llm requires --reranker.")
    evaluate(args)
