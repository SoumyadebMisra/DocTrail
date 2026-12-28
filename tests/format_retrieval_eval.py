"""Compare retrieval methods on Markdown, text, or synthetic text-native PDF indexes."""

import argparse
from pathlib import Path
from statistics import mean
from textwrap import wrap

import pymupdf

from askmydocs.pdf import pdf_pages
from askmydocs.ingestion import page_passages
from askmydocs.service.rag import default_model
from tests.hybrid_retrieval_eval import bm25_rankings, reciprocal_rank_fusion
from tests.recursive_chunking_eval import recursive_chunks
from tests.retrieval_chunking_eval import K, chunk_variants, covered_evidence, search_variant
from tests.test_retrieval_corpus import DOCUMENTS, ROOT, normalize, read_labeled_questions
from tests.test_retrieval_corpus import retrieval_metrics
from tests.token_chunking_eval import token_chunks, tokenized_documents


def pdf_test_text(text):
    # Keep the fixture portable across hosts using the PDF standard Courier font.
    return text.replace("–", "-").replace("—", "-").encode("ascii", errors="replace").decode("ascii")


def pdf_variants():
    fixed, recursive = [], []
    for path in sorted(DOCUMENTS.rglob("*")):
        if path.suffix.lower() not in (".md", ".txt") or not path.is_file():
            continue
        source = path.relative_to(DOCUMENTS).as_posix() + ".pdf"
        text = pdf_test_text(path.read_text(encoding="utf-8"))
        lines = [line for paragraph in text.splitlines()
                 for line in wrap(paragraph, 86, break_long_words=False, break_on_hyphens=False) or [""]]
        with pymupdf.open() as document:
            for start in range(0, len(lines), 52):
                page = document.new_page()
                page.insert_text((36, 40), "\n".join(lines[start:start + 52]), fontname="cour", fontsize=10)
            data = document.tobytes()
        pages = pdf_pages(data, source)
        for use_recursive, chunks in ((False, fixed), (True, recursive)):
            for index, chunk in enumerate(chunk for page in pages for chunk in page_passages(page, recursive=use_recursive)):
                chunks.append({**chunk, "source": source, "chunk_index": index})
    return {"Fixed 100/20 words": fixed, "Recursive 100/20 words": recursive}


def main(formats, output):
    questions, raw_labels = read_labeled_questions()
    model = default_model()
    variants = {}
    if {".md", ".txt"}.intersection(formats):
        fixed, _, sections = chunk_variants()
        text_variants = {
            "Fixed 100/20 words": fixed,
            "Recursive 100/20 words": recursive_chunks(),
            "Fixed 256/32 tokens": token_chunks(tokenized_documents(model.tokenizer), size=256, overlap=32),
        }
        variants.update({".md": {**text_variants, "Markdown sections": sections}, ".txt": text_variants})
    if ".pdf" in formats:
        variants[".pdf"] = pdf_variants()
    rows = [
        "## Retrieval by file format (k=5)",
        "",
        "Each index contains one format. Score questions with labeled evidence in that format.",
        "The precision ceiling is the average of min(5, labeled chunks) / 5 for the same questions.",
        "",
        "| Format | Chunking | Search | Questions | Precision@5 | Ceiling | Recall@5 | MRR | nDCG@5 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if ".pdf" in formats:
        rows[5:5] = ["PDFs are text-native exports of the same labeled corpus. They test extraction and pagination on a controlled layout.", ""]
    for suffix in formats:
        gold = {}
        for q in questions:
            if suffix == ".pdf":
                gold[q] = {source + ".pdf": [normalize(pdf_test_text(s)) for s in snippets]
                           for source, snippets in raw_labels[q].items()}
            else:
                gold[q] = {source: [normalize(s) for s in snippets]
                           for source, snippets in raw_labels[q].items() if Path(source).suffix == suffix}
        selected = [q for q in questions if gold[q]]
        for config, all_chunks in variants[suffix].items():
            chunks = [chunk for chunk in all_chunks if Path(chunk["source"]).suffix == suffix]
            relevant = {
                q: {f"{c['source']}#{c['chunk_index']}" for c in chunks if covered_evidence([c], gold[q])}
                for q in selected
            }
            dense = {q: [h["id"] for h in hits] for q, hits in search_variant(chunks, selected, model).items()}
            lexical = bm25_rankings(chunks, selected)
            hybrid = {q: reciprocal_rank_fusion(dense[q], lexical[q]) for q in selected}
            ceiling = mean(min(K, len(relevant[q])) / K for q in selected)
            for name, runs in (("MiniLM", dense), ("BM25", lexical), ("Hybrid", hybrid)):
                precision, recall, mrr, ndcg = map(mean, zip(*(
                    retrieval_metrics(runs[q], relevant[q], k=K) for q in selected
                )))
                rows.append(f"| {suffix} | {config} | {name} | {len(selected)} | "
                            f"{precision:.4f} | {ceiling:.4f} | {recall:.4f} | {mrr:.4f} | {ndcg:.4f} |")
    print("\n".join(rows))
    with output.open("a", encoding="utf-8") as report:
        report.write("\n\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", nargs="+", choices=(".md", ".txt", ".pdf"), default=(".md", ".txt", ".pdf"))
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "format-retrieval-results.md")
    args = parser.parse_args()
    main(args.format, args.output)
