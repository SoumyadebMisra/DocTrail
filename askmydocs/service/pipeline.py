"""Compose the server's retrieval and answer stages for every workspace query."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from fastapi.concurrency import run_in_threadpool

from askmydocs.answering import build_prompt
from askmydocs.embedding import DEFAULT_EMBEDDING, EMBEDDINGS
from askmydocs.service.comparison import changed_evidence, compare_snapshots, model_diff
from askmydocs.service.rag import GroundedAnswer, IndexPlan, IndexProfile, answer_with_usage, generator
from askmydocs.settings import setting
from askmydocs.token_budget import pack_prompt


@dataclass(frozen=True)
class ServerPipeline:
    index: IndexPlan
    answer_factory: Callable


def configured_pipeline(indexes, *, generate=None):
    model = setting("ASK_DOCS_EMBEDDING_MODEL").strip() or DEFAULT_EMBEDDING
    if model not in EMBEDDINGS:
        raise ValueError("ASK_DOCS_EMBEDDING_MODEL must be minilm or multi-qa-minilm.")
    plan = indexes.default_plan(IndexProfile(embedding_model=model))
    return ServerPipeline(plan, generator if generate is None else generate)


@dataclass(frozen=True)
class PipelineResult:
    evidence: list[dict]
    comparisons: list[dict]
    answer: GroundedAnswer


class RagOrchestrator:
    def __init__(self, *, retrieve, context_builder=pack_prompt, prompt_builder=build_prompt,
                 generate_answer=answer_with_usage, compare=compare_snapshots):
        self.retrieve = retrieve
        self.compare = compare
        self.context_builder = partial(context_builder, render_prompt=prompt_builder)
        self.generate_answer = generate_answer

    async def run(self, pipeline, *, versions, load_snapshot, question, search_text, history, compare):
        evidence = []
        snapshots = []
        for version in versions:
            documents = await run_in_threadpool(load_snapshot, version)
            if compare:
                snapshots.append((version, documents))
            evidence.extend(await self.retrieve(version, documents, search_text, plan=pipeline.index))

        comparisons = []
        if compare:
            comparisons = await run_in_threadpool(self.compare, snapshots, [item["path"] for item in evidence])
        sources = [*changed_evidence(comparisons), *evidence]

        def answer_question():
            generate = pipeline.answer_factory() if sources else None
            return self.generate_answer(question, sources, history, generate, model_diff(comparisons),
                                        context_builder=self.context_builder)

        answer = await run_in_threadpool(answer_question)
        return PipelineResult(evidence, comparisons, answer)
