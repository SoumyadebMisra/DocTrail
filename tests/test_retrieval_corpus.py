"""Score MiniLM and Chroma retrieval against labeled evidence in company-doc.

From the repository root, with the project environment activated:

    python -m tests.test_retrieval_corpus --test-id k-sweep --k 3 5 7 9
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory
import unittest

from askmydocs.service.rag import default_model
from askmydocs.vector_store import index_folder, open_collection, search


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "company-doc"
QUESTIONS = ROOT / "questions.txt"
LABELS = Path(__file__).with_name("retrieval_relevance.json")
REPORT = ROOT / "retrieval_results.md"
MAX_WORDS = 100
OVERLAP_WORDS = 20
TOP_K = 3


def normalize(text):
    return " ".join(text.casefold().split())


def read_labeled_questions():
    questions = [
        re.sub(r"^\d+\.\s*", "", line.strip())
        for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    if not questions or not all(questions):
        raise ValueError("Add non-empty questions to questions.txt.")
    if len(questions) != len(labels) or set(questions) != labels.keys():
        raise ValueError("Each question needs one entry in retrieval_relevance.json.")
    for evidence in labels.values():
        for source, snippets in evidence.items():
            document = normalize((DOCUMENTS / source).read_text(encoding="utf-8"))
            for snippet in snippets:
                if not normalize(snippet) or normalize(snippet) not in document:
                    raise ValueError(f"Evidence label missing from {source}: {snippet}")
    return questions, labels


def retrieval_metrics(ranked_ids, relevant_ids, *, k=TOP_K):
    relevant_ranks = [rank for rank, chunk_id in enumerate(ranked_ids, 1) if chunk_id in relevant_ids]
    top_ranks = [rank for rank in relevant_ranks if rank <= k]
    precision = len(top_ranks) / k
    recall = len(top_ranks) / len(relevant_ids) if relevant_ids else 0.0
    reciprocal_rank = 1 / relevant_ranks[0] if relevant_ranks else 0.0
    dcg = sum(1 / math.log2(rank + 1) for rank in top_ranks)
    ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant_ids)) + 1))
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0
    return precision, recall, reciprocal_rank, ndcg


def append_report(output, test_id, metrics_by_k, answerable, total):
    header = "| Test ID | k | Precision@k | Recall@k | MRR | nDCG@k |"
    has_report = output.exists() and output.stat().st_size > 0
    if has_report and header not in output.read_text(encoding="utf-8").splitlines():
        raise ValueError(f"{output} uses a different report format. Choose a new output file.")

    with output.open("a", encoding="utf-8") as report:
        if not has_report:
            report.write(
                "# Retrieval metrics\n\n"
                "Macro-average over answerable questions. Out-of-scope questions are searched "
                "and excluded from these ranking metrics. MRR uses the full ranking.\n\n"
                f"{header}\n| --- | ---: | ---: | ---: | ---: | ---: |\n"
            )
        label = test_id.replace("\\", "\\\\").replace("|", "\\|")
        for k, metrics in metrics_by_k.items():
            values = " | ".join(f"{value:.4f}" for value in metrics)
            report.write(f"| {label} | {k} | {values} |\n")
    print(f"\nScored {answerable} of {total} questions at k = {', '.join(map(str, metrics_by_k))}. "
          f"Appended {test_id} to {output}")


class RankingMetricTests(unittest.TestCase):
    def test_metrics_use_gold_passages_and_discount_rank(self):
        precision, recall, mrr, ndcg = retrieval_metrics(
            ["gap", "relevant-1", "other", "relevant-2"], {"relevant-1", "relevant-2"},
        )
        self.assertAlmostEqual(precision, 1 / 3)
        self.assertAlmostEqual(recall, 1 / 2)
        self.assertEqual(mrr, 1 / 2)
        self.assertAlmostEqual(ndcg, (1 / math.log2(3)) / (1 + 1 / math.log2(3)))

    def test_mrr_can_credit_a_hit_below_the_first_three(self):
        ranks = ["a", "b", "c", "hit"]
        self.assertEqual(retrieval_metrics(ranks, {"hit"}, k=3), (0, 0, 0.25, 0))
        self.assertEqual(retrieval_metrics(ranks, {"hit"}, k=5), (0.2, 1, 0.25, 1 / math.log2(5)))
        self.assertEqual(retrieval_metrics(["a", "b", "c"], set()), (0, 0, 0, 0))


class RetrievalCorpusTests(unittest.TestCase):
    # The normal suite skips model loading. Keep the previous opt-in command usable.
    test_id = (
        os.getenv("DOCTRAIL_TEST_ID", "manual")
        if os.getenv("DOCTRAIL_RUN_RETRIEVAL_EVAL") == "1"
        else None
    )
    output = REPORT
    cutoffs = (TOP_K,)

    def test_ingest_company_docs_and_search_all_questions(self):
        if self.test_id is None:
            self.skipTest("run with --test-id to load MiniLM and write retrieval metrics")
        questions, labels = read_labeled_questions()
        answerable = sum(bool(evidence) for evidence in labels.values())
        self.assertGreater(answerable, 0, "Label evidence for at least one answerable question")

        model = default_model()
        results = {k: [] for k in self.cutoffs}
        completed = 0
        with TemporaryDirectory() as directory:
            collection = open_collection(Path(directory) / "index", create=True)
            self.assertEqual(collection.count(), 0, "Each run must start with an empty index")
            indexed = index_folder(
                DOCUMENTS, collection, model, max_words=MAX_WORDS, overlap_words=OVERLAP_WORDS,
            )
            self.assertGreater(indexed, 0, "No passages were indexed from company-doc")
            self.assertEqual(collection.count(), indexed)
            chunks = collection.get(include=["documents", "metadatas"])
            candidates = [
                (chunk_id, meta["source"], normalize(text))
                for chunk_id, meta, text in zip(chunks["ids"], chunks["metadatas"], chunks["documents"], strict=True)
            ]

            for number, question in enumerate(questions, start=1):
                with self.subTest(question_number=number, question=question):
                    evidence = labels[question]
                    relevant_ids = {
                        chunk_id for chunk_id, source, text in candidates
                        if any(normalize(snippet) in text for snippet in evidence.get(source, []))
                    }
                    hits = search(question, collection, model, k=indexed)
                    self.assertEqual(len(hits), indexed)
                    scores = [hit["score"] for hit in hits]
                    self.assertTrue(all(math.isfinite(score) for score in scores))
                    self.assertEqual(scores, sorted(scores, reverse=True))
                    if evidence:
                        ranked_ids = [hit["id"] for hit in hits]
                        for k, scores_at_k in results.items():
                            scores_at_k.append(retrieval_metrics(ranked_ids, relevant_ids, k=k))
                    completed += 1

        if completed == len(questions):
            metrics_by_k = {
                k: tuple(mean(values) for values in zip(*scores_at_k))
                for k, scores_at_k in results.items()
            }
            append_report(self.output, self.test_id, metrics_by_k, answerable, len(questions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the corpus index and append retrieval metrics.")
    parser.add_argument("--test-id", required=True, help="Label for this run in the report")
    parser.add_argument("--k", nargs="+", type=int, default=[TOP_K], help="Ranking cutoffs to score")
    parser.add_argument("--output", type=Path, default=REPORT, help="Markdown report to append to")
    args = parser.parse_args()
    test_id = args.test_id.strip()
    if not test_id or len(test_id.splitlines()) != 1:
        parser.error("--test-id must be a non-empty single line")
    if any(k < 1 for k in args.k):
        parser.error("--k values must be positive integers")
    RetrievalCorpusTests.cutoffs = tuple(dict.fromkeys(args.k))
    RetrievalCorpusTests.test_id = test_id
    RetrievalCorpusTests.output = args.output
    unittest.main(argv=[__file__], verbosity=2)
