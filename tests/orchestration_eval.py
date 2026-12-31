"""Benchmark the LangGraph workflow on the three routing fixtures."""

import argparse
import asyncio
from dataclasses import asdict
import json
from math import ceil
from pathlib import Path
import re
from time import perf_counter

from askmydocs.service.langgraph_pipeline import LangGraphOrchestrator
from askmydocs.service.pipeline import configured_pipeline
from askmydocs.service.rag import Indexes
from askmydocs.service.snapshots import Version, archive_documents, read_archive
from tests.test_table_workspace import workbook_bytes


CASES = (
    ("Policy lookup", "What is the international return policy?", ("returns.md",)),
    ("Exact count", "How many returns did we receive in March 2026?", ("orders.xlsx",)),
    ("Mixed", "How many returns did we receive in March 2026, and what is the international return policy?",
     ("orders.xlsx", "returns.md")),
)


def fixture_snapshot():
    return archive_documents({
        "returns.md": "# Returns\nInternational orders can be returned within 30 days of delivery.",
        "orders.xlsx": workbook_bytes(),
    })


def fixture_answer(prompt):
    policy = re.search(r"^\[Source (\d+)\]\n[^\n]+ · returns\.md\n", prompt, re.MULTILINE)
    count = re.search(r"^\[Source (\d+)\]\n[^\n]+\nComputed table result\n", prompt, re.MULTILINE)
    if not policy:
        return ""
    citation = f"International orders can be returned within 30 days [Source {policy[1]}]."
    if count:
        return f"There were 2 returns in March 2026 [Source {count[1]}]. {citation}"
    return citation


async def benchmark(runs, output=None):
    data = fixture_snapshot()
    indexes = Indexes()
    pipeline = configured_pipeline(indexes, generate=lambda: fixture_answer)
    engine = LangGraphOrchestrator(retrieve=indexes.retrieve)
    version = Version("benchmark:v1", 1, "")
    print(f"P95 of {runs} warm runs per case (ms). Real retrieval, deterministic answer fixture.\n")
    print("| Question | LangGraph p95 | Citations |")
    print("| --- | ---: | --- |")
    report = {}
    for label, question, expected in CASES:
        async def ask():
            return await engine.run(
                pipeline, versions=[version], load_snapshot=lambda _: read_archive(data),
                question=question, search_text=question, history=[], compare=False,
            )

        reference = await ask()
        assert tuple(item["path"] for item in reference.answer.citations) == expected, reference.answer
        timings = []
        for _ in range(runs):
            start = perf_counter()
            result = await ask()
            timings.append(1000 * (perf_counter() - start))
            assert result == reference, label
        elapsed = sorted(timings)[ceil(0.95 * len(timings)) - 1]
        report[label] = {"p95_ms": round(elapsed, 3), "runs": runs, "result": asdict(reference)}
        print(f"| {label} | {elapsed:.2f} | {', '.join(expected)} |")
    if output:
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--output", type=Path, help="Write timings and expected results for parity checks.")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    asyncio.run(benchmark(args.runs, args.output))
