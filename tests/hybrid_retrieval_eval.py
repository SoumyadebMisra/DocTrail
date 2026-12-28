"""Compare MiniLM, SQLite FTS5 BM25, and RRF on the same chunks and questions."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import re
from statistics import mean, median
from tempfile import TemporaryDirectory

from askmydocs.ingestion import TEXT_EXTENSIONS
from askmydocs.lexical import build_lexical, lexical_rank, reciprocal_rank_fusion
from askmydocs.service.rag import default_model
from tests.retrieval_chunking_eval import (
    K, chunk_variants, covered_evidence, searchable_text, search_variant,
)
from tests.test_retrieval_corpus import (
    DOCUMENTS, REPORT, append_report, normalize, read_labeled_questions, retrieval_metrics,
)
from tests.token_chunking_eval import token_chunks, tokenized_documents


def bm25_rankings(chunks, questions):
    rows = ((f"{chunk['source']}#{chunk['chunk_index']}", searchable_text(chunk)) for chunk in chunks)
    with closing(build_lexical(rows)) as db:
        return {question: lexical_rank(db, question) for question in questions}


def measure(chunking, chunks, questions, labels, model, output, *, compare_search=True):
    by_id = {f"{chunk['source']}#{chunk['chunk_index']}": chunk for chunk in chunks}
    gold = {
        question: {chunk_id for chunk_id, chunk in by_id.items() if covered_evidence([chunk], evidence)}
        for question, evidence in labels.items() if evidence
    }
    dense = {
        question: [hit["id"] for hit in hits]
        for question, hits in search_variant(chunks, questions, model).items()
    }
    rankings = {"minilm": dense}
    if compare_search:
        lexical = bm25_rankings(chunks, questions)
        rankings.update(bm25=lexical, hybrid={
            question: reciprocal_rank_fusion(dense[question], lexical[question])
            for question in questions
        })

    lengths = [len(chunk["text"].split()) for chunk in chunks]
    stats = {
        "chunks": len(chunks), "min_words": min(lengths), "median_words": median(lengths),
        "max_words": max(lengths), "under_30_words": sum(size < 30 for size in lengths),
    }
    print(f"\n{chunking}: {stats}")
    results = {}
    for retriever, ranked in rankings.items():
        details = []
        scores = []
        for number, question in enumerate(questions, start=1):
            top = ranked[question][:K]
            relevant = gold.get(question)
            if relevant is not None:
                metrics = retrieval_metrics(ranked[question], relevant, k=K)
                scores.append(metrics)
            details.append({
                "number": number, "question": question,
                "relevant": sum(chunk_id in relevant for chunk_id in top) if relevant is not None else None,
                "top": top,
                "context_words": sum(len(by_id[chunk_id]["text"].split()) for chunk_id in top),
            })
        metrics = tuple(mean(values) for values in zip(*scores))
        answerable = [detail for detail in details if detail["relevant"] is not None]
        hits = [detail["relevant"] for detail in answerable]
        results[retriever] = {"metrics": metrics, "details": details}
        print(f"{retriever}: precision={metrics[0]:.4f} recall={metrics[1]:.4f} "
              f"MRR={metrics[2]:.4f} nDCG={metrics[3]:.4f} | "
              f"hits per answerable question={hits} | "
              f"mean context words={mean(detail['context_words'] for detail in answerable):.1f}")
        append_report(output, f"compare-{chunking}-{retriever}", {K: metrics}, len(gold), len(questions))
    return {"chunk_stats": stats, "retrievers": results}


def copy_without_heading_markers(destination):
    # Keep the heading words and paragraphs while removing only Markdown's heading syntax.
    for source in sorted(DOCUMENTS.rglob("*")):
        if not source.is_file() or source.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        text = source.read_text(encoding="utf-8")
        if source.suffix.lower() == ".md":
            text = re.sub(r"(?m)^( {0,3})#{1,6}[ \t]+", r"\1", text)
        target = destination / source.relative_to(DOCUMENTS)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def main(output, trace_path):
    questions, raw_labels = read_labeled_questions()
    labels = {
        question: {source: [normalize(snippet) for snippet in snippets]
                   for source, snippets in raw_labels[question].items()}
        for question in questions
    }
    model = default_model()
    fixed, prefixed, sections = chunk_variants()
    token_windows = token_chunks(tokenized_documents(model.tokenizer), size=256, overlap=32)
    variants = {
        "markdown-sections": sections,
        "fixed-100-20": fixed,
        "fixed-100-20-with-headings": prefixed,
        "token-256-32": token_windows,
    }
    results = {
        name: measure(name, chunks, questions, labels, model, output)
        for name, chunks in variants.items()
    }
    with TemporaryDirectory() as directory:
        temporary = Path(directory)
        copy_without_heading_markers(temporary)
        fixed, _, sections = chunk_variants(temporary)
        for name, chunks in (("markers-removed-fixed", fixed), ("markers-removed-sections", sections)):
            results[name] = measure(name, chunks, questions, labels, model, output, compare_search=False)
    if trace_path:
        trace_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT, help="Markdown report to append to")
    parser.add_argument("--trace", type=Path, help="Optional JSON with scores and top-five chunk IDs")
    args = parser.parse_args()
    main(args.output, args.trace)
