"""Compare 256/32, 512/64, and 1024/128 token windows on the same vector index setup."""

import argparse
import json
from pathlib import Path

from askmydocs.ingestion import TEXT_EXTENSIONS, token_windows
from askmydocs.service.rag import default_model
from tests.retrieval_chunking_eval import K, evaluate, search_variant
from tests.test_retrieval_corpus import DOCUMENTS, REPORT, append_report, normalize, read_labeled_questions


EXPERIMENTS = (("A", 256, 32), ("B", 512, 64), ("C", 1024, 128))


def token_chunks(documents, size, overlap):
    chunks = []
    for source, text, offsets in documents:
        for index, (start, end, count) in enumerate(token_windows(offsets, size, overlap)):
            chunks.append({
                "source": source,
                "text": text[start:end],
                "chunk_index": index,
                "window_tokens": count,
            })
    return chunks


def tokenized_documents(tokenizer, folder=DOCUMENTS):
    documents = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS:
            text = path.read_text(encoding="utf-8")
            offsets = tokenizer(text, add_special_tokens=False, truncation=False,
                                return_offsets_mapping=True)["offset_mapping"]
            documents.append((path.relative_to(folder).as_posix(), text, offsets))
    return documents


def measure(output, trace_path):
    questions, raw_labels = read_labeled_questions()
    labels = {
        question: {source: [normalize(term) for term in terms]
                   for source, terms in raw_labels[question].items()}
        for question in questions
    }
    model = default_model()
    tokenizer = model.tokenizer
    documents = tokenized_documents(tokenizer)

    limit = model.max_seq_length
    print(f"Encoder limit: {limit} tokens including special tokens. "
          f"Longest file: {max(len(offsets) for _, _, offsets in documents)} text tokens.")
    trace = []
    answerable = sum(bool(labels[question]) for question in questions)
    for name, size, overlap in EXPERIMENTS:
        test_id = f"tokens-{name}-{size}-{overlap}"
        chunks = token_chunks(documents, size, overlap)
        lengths = [len(tokenizer(chunk["text"], truncation=False)["input_ids"]) for chunk in chunks]
        over_limit = sum(length > limit for length in lengths)
        print(f"\n{test_id}: {len(chunks)} chunks, {over_limit} exceed the encoder limit, "
              f"longest input {max(lengths)} tokens")
        rankings = search_variant(chunks, questions, model)
        metrics = evaluate(test_id, rankings, labels)
        append_report(output, test_id, {K: metrics}, answerable, len(questions))
        trace.append({
            "test_id": test_id, "size": size, "overlap": overlap,
            "chunks": len(chunks), "chunk_lengths": lengths, "over_limit": over_limit,
            "rankings": {question: rankings[question][:K] for question in questions},
        })
    if trace_path:
        trace_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT, help="Markdown metrics report to append to")
    parser.add_argument("--trace", type=Path, help="Optional JSON with each experiment's top five passages")
    args = parser.parse_args()
    measure(args.output, args.trace)
