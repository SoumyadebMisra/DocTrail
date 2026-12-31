"""Compare recursive splitting and parent expansion on the labeled corpus."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

from askmydocs.ingestion import TEXT_EXTENSIONS
from askmydocs.recursive import recursive_ranges
from askmydocs.service.rag import default_model
from tests.hybrid_retrieval_eval import copy_without_heading_markers, measure
from tests.retrieval_chunking_eval import (
    MAX_PARENT_WORDS, Section, covered_evidence, expand_best_parent,
)
from tests.test_retrieval_corpus import (
    DOCUMENTS, REPORT, normalize, read_labeled_questions,
)


def parent_groups(ranges):
    group = []
    for start, end in ranges:
        if group and end - group[0][0] > MAX_PARENT_WORDS:
            yield group
            group = []
        group.append((start, end))
    if group:
        yield group


def recursive_chunks(folder=DOCUMENTS):
    chunks = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        source = path.relative_to(folder).as_posix()
        text = path.read_text(encoding="utf-8")
        words = list(re.finditer(r"\S+", text))
        index = 0
        for group in parent_groups(recursive_ranges(text, words)):
            first, last = group[0][0], group[-1][1]
            parent = Section(first, (), text[words[first].start():words[last - 1].end()])
            for start, end in group:
                chunks.append({
                    "id": f"{source}#{index}",
                    "source": source,
                    "chunk_index": index,
                    "text": text[words[start].start():words[end - 1].end()],
                    "parent": parent,
                })
                index += 1
    return chunks


def compare_parent_context(chunks, retrieval, labels):
    by_id = {chunk["id"]: chunk for chunk in chunks}
    comparisons = {}
    for retriever, result in retrieval["retrievers"].items():
        details = []
        for question in result["details"]:
            evidence = labels[question["question"]]
            if not evidence:
                continue
            top = [by_id[chunk_id] for chunk_id in question["top"]]
            expanded = list(expand_best_parent(top, require_heading=False))
            original_evidence = covered_evidence(top, evidence)
            parent_evidence = covered_evidence(expanded, evidence)
            details.append({
                "number": question["number"],
                "evidence_before": len(original_evidence),
                "evidence_after": len(parent_evidence),
                "evidence_added": sorted(parent_evidence - original_evidence),
                "evidence_lost": sorted(original_evidence - parent_evidence),
                "words_before": question["context_words"],
                "words_after": sum(len(chunk["text"].split()) for chunk in expanded),
            })
        evidence_before = mean(item["evidence_before"] for item in details)
        evidence_after = mean(item["evidence_after"] for item in details)
        words_before = mean(item["words_before"] for item in details)
        words_after = mean(item["words_after"] for item in details)
        print(f"Parent expansion, {retriever}: "
              f"{evidence_before:.1f} → {evidence_after:.1f} labeled snippets, "
              f"{words_before:.1f} → {words_after:.1f} context words")
        comparisons[retriever] = details
    return comparisons


def main(output, trace_path):
    questions, raw_labels = read_labeled_questions()
    labels = {
        question: {source: [normalize(snippet) for snippet in snippets]
                   for source, snippets in raw_labels[question].items()}
        for question in questions
    }
    model = default_model()
    chunks = recursive_chunks()
    recursive = measure("recursive-100-20", chunks, questions, labels, model, output)
    hierarchy = compare_parent_context(chunks, recursive, labels)
    with TemporaryDirectory() as directory:
        temporary = Path(directory)
        copy_without_heading_markers(temporary)
        markers_removed = measure("recursive-markers-removed", recursive_chunks(temporary),
                                  questions, labels, model, output, compare_search=False)
    if trace_path:
        result = {"recursive": recursive, "parent_context": hierarchy, "markers_removed": markers_removed}
        trace_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT, help="Markdown metrics report to append to")
    parser.add_argument("--trace", type=Path, help="Optional JSON with per-question results")
    args = parser.parse_args()
    main(args.output, args.trace)
