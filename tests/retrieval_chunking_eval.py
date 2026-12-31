"""Compare four retrieval contexts offline with one model and the same gold evidence.

Run with python -m tests.retrieval_chunking_eval
"""

import argparse
from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from askmydocs.chunking import chunk_text
from askmydocs.ingestion import TEXT_EXTENSIONS, load_chunks
from askmydocs.service.rag import default_model
from askmydocs.vector_store import index_chunks, open_collection, search
from tests.test_retrieval_corpus import (
    DOCUMENTS, MAX_WORDS, OVERLAP_WORDS, REPORT, append_report, normalize,
    read_labeled_questions, retrieval_metrics,
)


K = 5
MAX_PARENT_WORDS = 200
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")


@dataclass(frozen=True)
class Section:
    start: int
    headings: tuple[str, ...]
    text: str


def markdown_sections(text):
    headings = []
    lines = []
    start = offset = 0
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            if lines:
                yield Section(start, tuple(title for _, title in headings), "\n".join(lines))
            level = len(match[1])
            headings = [(depth, title) for depth, title in headings if depth < level]
            headings.append((level, match[2]))
            lines = []
            start = offset
        lines.append(line)
        offset += len(line.split())
    if lines:
        yield Section(start, tuple(title for _, title in headings), "\n".join(lines))


def paragraph_chunks(text):
    pending = []
    for paragraph in re.split(r"\n[ \t]*\n", text):
        words = paragraph.split()
        if len(pending) + len(words) > MAX_WORDS and pending:
            yield " ".join(pending)
            pending = []
        if len(words) > MAX_WORDS:
            yield from chunk_text(paragraph, MAX_WORDS, OVERLAP_WORDS)
        else:
            pending.extend(words)
    if pending:
        yield " ".join(pending)


def chunk_variants(folder=DOCUMENTS):
    baseline = [chunk for chunk in load_chunks(folder, max_words=MAX_WORDS, overlap_words=OVERLAP_WORDS)
                if Path(chunk["source"]).suffix.lower() in TEXT_EXTENSIONS]
    prefixed, section_chunks = [], []
    stride = MAX_WORDS - OVERLAP_WORDS
    for source, chunks in groupby(baseline, key=lambda chunk: chunk["source"]):
        original = list(chunks)
        if Path(source).suffix.lower() != ".md":
            prefixed.extend(original)
            section_chunks.extend(original)
            continue
        sections = list(markdown_sections((folder / source).read_text(encoding="utf-8")))
        starts = [section.start for section in sections]
        for chunk in original:
            section = sections[bisect_right(starts, chunk["chunk_index"] * stride) - 1]
            prefixed.append({**chunk, "headings": section.headings})

        index = 0
        for section in sections:
            for text in paragraph_chunks(section.text):
                section_chunks.append({
                    "text": text, "source": source, "chunk_index": index,
                    "headings": section.headings, "parent": section,
                })
                index += 1
    return baseline, prefixed, section_chunks


def searchable_text(chunk):
    headings = " > ".join(chunk.get("headings", ()))
    return f"{headings}\n\n{chunk['text']}" if headings else chunk["text"]


def search_variant(chunks, questions, model, *, k=None, timings=None):
    by_id = {f"{chunk['source']}#{chunk['chunk_index']}": chunk for chunk in chunks}
    embedding_inputs = [{**chunk, "text": searchable_text(chunk)} for chunk in chunks]

    with TemporaryDirectory() as directory:
        collection = open_collection(Path(directory) / "index", create=True)
        count = index_chunks(collection, model, embedding_inputs)
        rankings = {}
        limit = count if k is None else min(k, count)
        for question in questions:
            start = perf_counter()
            hits = search(question, collection, model, k=limit)
            if timings is not None:
                timings[question] = (perf_counter() - start) * 1000
            ids = {hit["id"] for hit in hits}
            if len(hits) != limit or len(ids) != limit or not ids <= by_id.keys():
                raise ValueError(f"Incomplete ranking for {question}")
            rankings[question] = [
                {**by_id[hit["id"]], "id": hit["id"], "score": hit["score"]} for hit in hits
            ]
    return rankings


def expand_best_parent(top_hits, *, require_heading=True):
    """Replace hits from at most one group with its bounded parent."""
    for hit in top_hits:
        parent = hit.get("parent")
        if parent is None or (require_heading and not parent.headings):
            continue
        size = len(parent.text.split())
        if len(hit["text"].split()) < size <= MAX_PARENT_WORDS:
            for other in top_hits:
                if other["id"] == hit["id"]:
                    yield {**hit, "text": parent.text}
                elif other["source"] != hit["source"] or other.get("parent") != parent:
                    yield other
            return
    yield from top_hits


def covered_evidence(chunks, evidence):
    return {
        (chunk["source"], term)
        for chunk in chunks
        for term in evidence.get(chunk["source"], ())
        if term in normalize(chunk["text"])
    }


def evaluate(stage, rankings, labels, *, expand=False):
    scores, complete, words, ceilings = [], [], [], []
    for number, (question, evidence) in enumerate(labels.items(), 1):
        ranked = rankings[question]
        top = ranked[:K]
        if not evidence:
            print(f"Q{number:02} out of scope: {top[0]['id']} {top[0]['score']:.3f}")
            continue

        target = {(source, term) for source, terms in evidence.items() for term in terms}
        relevant = {chunk["id"] for chunk in ranked if covered_evidence([chunk], evidence)}
        scores.append(retrieval_metrics([chunk["id"] for chunk in ranked], relevant, k=K))
        ceilings.append(min(K, len(relevant)) / K)
        context = list(expand_best_parent(top)) if expand else top
        covered = covered_evidence(context, evidence)
        complete.append(covered == target)
        words.append(sum(len(chunk["text"].split()) for chunk in context))
        ranks = [rank for rank, chunk in enumerate(ranked, 1) if chunk["id"] in relevant]
        print(f"Q{number:02} relevant ranks={ranks} evidence={len(covered)}/{len(target)} words={words[-1]}")
        for source, term in sorted(target - covered):
            print(f"    Missing in context: {source} — {term}")

    metrics = tuple(mean(values) for values in zip(*scores))
    print(f"{stage}: precision={metrics[0]:.4f} recall={metrics[1]:.4f} "
          f"MRR={metrics[2]:.4f} nDCG={metrics[3]:.4f} | "
          f"all evidence={sum(complete)}/{len(complete)} mean context words={mean(words):.1f} "
          f"precision ceiling={mean(ceilings):.4f}")
    return metrics


def main(output):
    questions, raw_labels = read_labeled_questions()
    labels = {
        question: {source: [normalize(term) for term in terms] for source, terms in raw_labels[question].items()}
        for question in questions
    }
    baseline, prefixed, sections = chunk_variants()
    model = default_model()
    answerable = sum(bool(evidence) for evidence in labels.values())
    if not answerable:
        raise ValueError("Label evidence for at least one answerable question.")
    for name, chunks in (("fixed-windows", baseline), ("heading-prefix", prefixed), ("markdown-sections", sections)):
        print(f"\n{name} ({len(chunks)} chunks)")
        rankings = search_variant(chunks, questions, model)
        metrics = evaluate(name, rankings, labels)
        append_report(output, name, {K: metrics}, answerable, len(questions))

    print("\nparent-expansion (same child rankings as markdown-sections)")
    metrics = evaluate("parent-expansion", rankings, labels, expand=True)
    append_report(output, "parent-expansion", {K: metrics}, answerable, len(questions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT, help="Markdown metrics report to append to")
    main(parser.parse_args().output)
