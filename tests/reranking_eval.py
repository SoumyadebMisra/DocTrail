"""Compare vector top five, vector top three, and cross-encoder top three offline."""

import argparse
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from time import perf_counter
from typing import Callable

import requests
from sentence_transformers import CrossEncoder

from askmydocs.generation import generate_answer
from askmydocs.service.rag import answer_question, default_model
from tests.retrieval_chunking_eval import chunk_variants, covered_evidence, search_variant
from tests.test_retrieval_corpus import normalize, read_labeled_questions


RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RUNS = ("vector-5", "vector-3", "reranked-3")


def rerank(question, hits, model):
    pairs = [(question, hit["text"]) for hit in hits]
    scores = model.predict(pairs, batch_size=len(pairs), show_progress_bar=False)
    return sorted(
        ({**hit, "reranker_score": float(score)} for hit, score in zip(hits, scores, strict=True)),
        key=lambda hit: hit["reranker_score"],
        reverse=True,
    )


def summarize_context(hits, evidence):
    passages = [
        {key: hit[key] for key in ("id", "source", "text", "score", "reranker_score") if key in hit}
        for hit in hits
    ]
    target = {(source, snippet) for source, snippets in evidence.items() for snippet in snippets}
    covered = covered_evidence(hits, evidence)
    return {
        "passages": passages,
        "relevant_passages": sum(bool(covered_evidence([hit], evidence)) for hit in hits),
        "words": sum(len(hit["text"].split()) for hit in hits),
        "missing_evidence": sorted(target - covered),
    }


@dataclass
class CaptureAnswer:
    generate: Callable[[str], str]
    raw: str = ""

    def __call__(self, prompt):
        self.raw = self.generate(prompt)
        return self.raw


def generate_for_context(question, passages, generate):
    evidence = [
        {**passage, "path": passage["source"], "version_label": "v1"}
        for passage in passages
    ]
    generator = CaptureAnswer(generate)
    start = perf_counter()
    answer, citations, warning = answer_question(question, evidence, [], generator)
    return {
        "answer": answer, "raw_answer": generator.raw, "warning": warning,
        "citations": [{"number": citation["number"], "id": citation["id"]} for citation in citations],
        "generation_ms": (perf_counter() - start) * 1000,
    }


def generate_with_llama_server(prompt, *, model, port):
    response = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "seed": 42, "max_tokens": 160,
    }, timeout=(5, 120))
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def evaluate(reranker, output, llm, generate=None):
    questions, raw_labels = read_labeled_questions()
    _, _, chunks = chunk_variants()
    vector_ms = {}
    rankings = search_variant(chunks, questions, default_model(), k=5, timings=vector_ms)
    rerank(questions[0], rankings[questions[0]], reranker)

    traces = []
    for question in questions:
        labels = {source: [normalize(snippet) for snippet in snippets]
                  for source, snippets in raw_labels[question].items()}
        hits = rankings[question]
        start = perf_counter()
        reranked = rerank(question, hits, reranker)
        reranking_ms = (perf_counter() - start) * 1000
        contexts = dict(zip(RUNS, (hits, hits[:3], reranked[:3]), strict=True))
        traces.append({
            "question": question, "answerable": bool(labels),
            "vector_ms": vector_ms[question], "reranking_ms": reranking_ms,
            "runs": {name: summarize_context(contexts[name], labels) for name in RUNS},
        })

    result = {"reranker": RERANKER, "llm": llm, "questions": traces}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved retrieval comparison for {len(traces)} questions.", flush=True)
    if generate is None:
        return
    print(f"Warming up local model {llm}.", flush=True)
    generate("Reply with the word ready.")
    for index, trace in enumerate(traces):
        # Rotate the order so each context size runs first equally often.
        offset = index % len(RUNS)
        for name in RUNS[offset:] + RUNS[:offset]:
            run = trace["runs"][name]
            run.update(generate_for_context(trace["question"], run["passages"], generate))
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if any(trace["runs"][name]["warning"] for name in RUNS):
            raise RuntimeError(f"Answer generation failed on question {index + 1}. See {output}.")
        print(f"Generated three answers for question {index + 1}/{len(traces)}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reranker", default=RERANKER, help="Hugging Face checkpoint or local copy")
    parser.add_argument("--llm", help="Local model for answer and citation evaluation")
    parser.add_argument("--llama-server-port", type=int, help="Use a local llama-server instead of Ollama")
    parser.add_argument("--output", required=True, type=Path, help="Path for the JSON trace")
    args = parser.parse_args()
    generate = None
    if args.llm and args.llama_server_port:
        generate = partial(generate_with_llama_server, model=args.llm, port=args.llama_server_port)
    elif args.llm:
        generate = partial(generate_answer, model=args.llm, cloud=False)
    evaluate(CrossEncoder(args.reranker, device="cpu"), args.output, args.llm, generate)
